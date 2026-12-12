"""
Frozen feature extractors for stage 3 (Amendments 33, 35, 36, 37).

    resnet18_l3   ResNet-18, ImageNet, cut after layer3, average-pooled: 256.
                  The study's own extractor (models/backbone.py), unchanged.
    densenet121   DenseNet-121, torchvision IMAGENET1K_V1, the final pooled
                  features: ReLU after the last norm, global average pool: 1,024.
    vit_b16       ViT-B/16, torchvision IMAGENET1K_V1, the class token after the
                  encoder's final layer norm: 768.

WHY THESE CUTS. DenseNet-121 and ViT-B/16 give their standard final features,
the ones MedMNIST+ (Doerrich et al.) and Duong et al. (2026, "globally pooled
penultimate activations", 1,024 for DenseNet-121) use, so our numbers can sit
beside theirs. ResNet-18 keeps the study's cut after layer3, so E1 changes only
the image size. A DenseNet or ViT "stage" is not a ResNet stage, so no common
cut exists; this is stated in the paper (decided 2 December 2026).

Each extractor is exactly the torchvision forward pass up to the classifier,
written out so the cut is visible:

    densenet121   torchvision DenseNet.forward = features -> relu -> pool ->
                  flatten -> classifier. We stop before the classifier.
    vit_b16       torchvision VisionTransformer.forward = process_input -> class
                  token -> encoder (whose last module is the final LayerNorm)
                  -> x[:, 0] -> heads. We replace heads by the identity.

All three are frozen (requires_grad False) and in evaluation mode (no dropout;
BatchNorm uses its stored statistics), so an image maps to the same features
whichever batch it is in, up to floating-point summation order.

The input is what the study's pipeline produces (data/medmnist_loader.py,
GPUBatches._to_input): [B, 3, 224, 224], scaled to [0, 1], grey images copied to
three channels, normalised with the ImageNet means and standard deviations.
All three backbones were trained on ImageNet with those statistics; ViT-B/16's
own transform resizes to 256 and crops to 224, which is not used, so that every
backbone sees the same image (Amendment 33, section 9).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

import config


class DenseNet121Features(nn.Module):
    def __init__(self):
        super().__init__()
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = m.features
        self.weights_url = tvm.DenseNet121_Weights.IMAGENET1K_V1.url

    def forward(self, x):
        h = F.relu(self.features(x), inplace=False)
        h = F.adaptive_avg_pool2d(h, (1, 1))
        return torch.flatten(h, 1)


class ViTB16ClassToken(nn.Module):
    def __init__(self):
        super().__init__()
        m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads = nn.Identity()
        self.vit = m
        self.weights_url = tvm.ViT_B_16_Weights.IMAGENET1K_V1.url

    def forward(self, x):
        return self.vit(x)          # the class token after the final LayerNorm


def build_extractor(name):
    """A frozen extractor in evaluation mode, on config.DEVICE."""
    if name not in config.BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; expected one of {config.BACKBONES}")
    if name == "resnet18_l3":
        from models.backbone import TruncatedResNet18
        m = TruncatedResNet18(freeze_policy="all")
        m.weights_url = tvm.ResNet18_Weights.IMAGENET1K_V1.url
    elif name == "densenet121":
        m = DenseNet121Features()
    else:
        m = ViTB16ClassToken()
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    return m.to(config.DEVICE)


def check_dim(name, extractor):
    """The feature width the rest of the code assumes (config.FEATURE_DIMS)."""
    with torch.inference_mode():
        out = extractor(torch.zeros(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE,
                                    device=config.DEVICE))
    want = config.FEATURE_DIMS[name]
    if tuple(out.shape) != (2, want):
        raise RuntimeError(f"{name}: features of shape {tuple(out.shape)}, expected (2, {want})")
    return want
