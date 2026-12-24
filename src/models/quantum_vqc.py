"""
Variational quantum circuit head, with optional data re-uploading.

    z_tilde -> [AngleEmbedding(Y) -> StronglyEntanglingLayers]^R -> <X_i>  in R^d

Returns d expectation values, consumed by the same shared Linear(d, C)
classifier every other arm uses.

WHY RE-UPLOADING IS A SEPARATE ARM
----------------------------------
With a single encoding (R=1), RY(theta) = exp(-i*theta*Y/2) has generator Y/2
with eigenvalues +-1/2. Schuld, Sweke & Meyer (2021) show the accessible
frequency spectrum is the set of eigenvalue DIFFERENCES, here {-1, 0, +1}, so
the model can only represent degree-one trigonometric polynomials per input.
Across d features the joint spectrum is {-1,0,1}^d: 81 basis functions at d=4.

Perez-Salinas et al. (2020) establish that repeating the encoding R times widens
this to {-R..R} per coordinate, and that expressivity tracks spectral richness -
universality requires it.

So if the single-encoding VQC underperforms, two explanations compete:
    (a) the quantum coefficient manifold is a poor inductive bias, or
    (b) the frequency spectrum is simply too narrow.
Only (b) is testable by widening the spectrum, and this arm does exactly that.

THE PARAMETER BUDGET IS DELIBERATELY IDENTICAL
----------------------------------------------
    quantum_vqc      R=1, 2 layers          ->  3*2*d = 24 params, 3^d =  81 basis
    quantum_reupload R=2, 1 layer per block ->  3*2*d = 24 params, 5^d = 625 basis

Same trainable parameters and the same readout width. The intended difference
is spectral richness.

CORRECTION, 31 October 2026 (Amendment 26). The two circuits ALSO differ in
their second entangling layer, which the line above used to deny. PennyLane's
StronglyEntanglingLayers sets the CNOT range of layer l to (l mod (d-1)) + 1
when `ranges` is not given, and the count starts again at every call:

    quantum_vqc      one call, 2 layers           ->  ranges (1, 2)
    quantum_reupload two calls, 1 layer per block ->  ranges (1), (1)

At d=4 the second layer's CNOTs are 0->2, 1->3, 2->0, 3->1 in quantum_vqc and
0->1, 1->2, 2->3, 3->0 in quantum_reupload. The spectrum and the parameter count
are unaffected (both are fixed by the encoding and by 3*L*d), but the
reachable coefficient manifold may differ, so reupload - vqc is not a pure
re-uploading contrast. quantum_vqc_range1 (below) is the single-encoding
circuit with ranges (1, 1): reupload - vqc_range1 differs ONLY in the second
encoding, and vqc_range1 - vqc ONLY in the second layer's range.

WHY `ranges` IS OPTIONAL AND OFF BY DEFAULT
-------------------------------------------
When ranges is None the template is called exactly as before, with no ranges
argument, so every existing arm builds a bit-identical circuit and all recorded
runs stay reproducible. Only an arm that passes ranges explicitly changes.

WHY THE READOUT IS ITS OWN CONTROLLED AXIS
-------------------------------------------
The original hypothesis behind this project was that a quantum circuit helps
because superposition gives access to a 2^d-dimensional state. At d=4 that state
has 16 complex amplitudes - but the default readout extracts only d = 4 numbers
from it, one single-qubit expectation per wire. Twelve dimensions are simply
never measured.

That is arguably the deepest reason the hypothesis failed, and it is a different
statement from "the output is classically simulable". A reviewer will ask
whether the state was actually used, and "we measured four numbers out of
sixteen" is not a satisfying answer unless the alternative was tried.

    readout="single"   d expectations          <X_i>            d = 4 outputs
    readout="pairs"    + all 2-local terms     <X_i X_j>, i<j   d + d(d-1)/2 = 10
    readout="padded"   d expectations, tiled to the width of "pairs"

CRITICALLY, THIS DOES NOT ESCAPE DEQUANTIZATION. <X_i X_j> is, like <X_i>, a
quadratic form in the amplitudes, so it lies in the same 3^d trigonometric span.
The circuit's function class is unchanged. What changes is how much of that span
the measurement can reach: 10 independent projections instead of 4, from an
identical circuit with identical parameters.

WHAT "padded" IS FOR. Widening the readout also widens the shared classifier,
from Linear(d, C) to Linear(d + d(d-1)/2, C) - at d=4 with two classes, 10
parameters become 22. So a naive "pairs beats single" result is confounded: the
gain could be the extra classifier capacity rather than the extra information.

"padded" repeats the SAME d expectations until it is as wide as "pairs". It
therefore carries exactly the same information and exactly the same classifier
size. The clean contrast is:

    pairs vs padded   ->  isolates INFORMATION  (identical parameter counts)
    pairs vs single   ->  the headline number, with the classifier delta stated

If pairs beats padded, richer measurement genuinely helps. If pairs beats single
but ties padded, the gain was twelve classifier parameters and should be
reported as such.

WHY THE ANSATZ IS ITS OWN CONTROLLED AXIS
------------------------------------------
Published work on quantum-classical CNNs for medical imaging reports that
"classification performance varies significantly depending on the quantum
circuit and the parameters used". A study that tests one ansatz and concludes
"the quantum head does not help" is answerable with "you picked the wrong
circuit".

    ansatz="strong"   StronglyEntanglingLayers, (L, d, 3) -> 3*L*d params
    ansatz="basic"    BasicEntanglerLayers,     (L', d)   ->   L'*d params

PARITY IS PRESERVED BY SCALING DEPTH. BasicEntanglerLayers carries one rotation
per wire per layer against StronglyEntanglingLayers' three, so the basic arm
uses L' = 3L layers - six instead of two - and both hold exactly 3*L*d
parameters at every d. Depth therefore differs as a NECESSARY consequence of
holding parameters fixed; the depth sweep (L in {1,2,4}) already showed depth
effects here are parameter-driven, so this is the right axis to hold.

CRITICALLY, THE ANSATZ CANNOT ESCAPE DEQUANTIZATION. The accessible frequency
spectrum is fixed by the ENCODING - AngleEmbedding(Y), single upload, generator
eigenvalues +-1/2 - not by the variational structure that follows it. Both
ansaetze therefore produce outputs in the SAME 3^d trigonometric span. What
differs is which 3*L*d-dimensional coefficient manifold inside that span is
reachable. So this arm cannot rescue expressivity; it tests whether the
conclusion is an artifact of one particular manifold.

THE CIRCUIT WITHOUT ENTANGLEMENT (Amendment 33, E3, 9 December 2026)
---------------------------------------------------------------------
entangle=False keeps the encoding, the Rot gates, their 24 parameters and their
initialisation exactly, and removes every CNOT. Each qubit then evolves alone,
so output i depends only on input i:

    <X_i> = a_i cos(z_i) + b_i sin(z_i)

(single-qubit RY(z)|0> has <X> = sin z, <Y> = 0, <Z> = cos z, and a rotation
mixes them linearly). With the shared linear classifier, the model becomes
additive across the four coordinates - a much smaller function class than the
81-function span of the entangled circuit. It answers whether entanglement is
needed for any of the n = 5 gain. Bowles et al. (2024) and Siraj B et al. (2026)
found removing entanglement often did not hurt; Duong et al. built their
unentangled control the same way.

PREDICTIONS (written before any run; Amendment 33): no-CNOT - VQC at n = 5 is not
negative (E3-P1); at n = 100 it is negative (E3-P2); no-CNOT - matched at n = 5 is
positive (E3-P3).

The default (entangle=True) builds the circuit exactly as before.

DIFF METHOD
-----------
diff_method="backprop" on default.qubit. Measured on the project hardware
(A100 MIG 3g.20gb, batch 32):

    d      backprop/GPU   adjoint/GPU   lightning/CPU
    4        0.026 s        1.79 s         4.07 s
    8        0.054 s        5.32 s         7.57 s
    16       0.357 s       >700   s        93.1  s

Backprop builds a native torch graph, so gradient flow into the bottleneck and
layer3 is guaranteed by construction rather than by convention. (Adjoint was
verified to agree with backprop to ~3e-7 at PennyLane 0.42.3, so it is correct
here - simply far slower.) Backprop requires default.qubit; lightning.qubit
supports adjoint only.

Re-uploading roughly multiplies circuit depth by R, so expect ~R x the step time.
"""
import math

import torch
import torch.nn as nn
import pennylane as qml

from .heads import init_weights


class VQCHead(nn.Module):
    """
    n_qubits equals the bottleneck dimension d, so the quantum arm faces exactly
    the same information bottleneck as every classical arm.

    Trainable quantum parameters: 3 * n_layers * d, independent of n_uploads.
    Weights initialised N(0, 0.1): small variance delays barren plateaus, which
    matter at d=16 where gradient variance is ~62x smaller than at d=4.

    Args:
        d:          qubits == bottleneck dimension
        n_layers:   total StronglyEntanglingLayers, split evenly across uploads
        n_uploads:  R. 1 reproduces the original single-encoding circuit exactly.
        ranges:     CNOT range of every StronglyEntanglingLayers layer, in circuit
                    order (length n_layers). None keeps PennyLane's default,
                    restarted at each encoding block (see the module docstring).
    """

    def __init__(self, d: int, n_layers: int = 2, n_uploads: int = 1,
                 device_name: str = "default.qubit",
                 diff_method: str = "backprop",
                 init_std: float = 0.1, readout: str = "single",
                 ansatz: str = "strong", ranges=None, entangle: bool = True,
                 x_strings=None, uniform_start: bool = False):
        """x_strings (Amendment 55 B): the wires of the X-string measured for each output, instead of the
        single X_i. None (default) builds the circuit exactly as before.
        uniform_start (Amendment 57 A): the angles start uniform on [0, 2 pi), PennyLane's own default, instead
        of N(0, init_std^2). The study's normal draw is made first and each value mapped through its own
        cumulative distribution, so the random stream is used exactly as before and everything drawn after the
        circuit (projection, classifier) starts as in the same seed's quantum_vqc run: only the angles differ."""
        super().__init__()
        if x_strings is not None:
            x_strings = tuple(tuple(int(w) for w in ws) for ws in x_strings)
            if readout != "single" or len(x_strings) != d or any(
                    not ws or len(set(ws)) != len(ws) or min(ws) < 0 or max(ws) >= d for ws in x_strings):
                raise ValueError(f"x_strings needs readout='single' and {d} non-empty sets of wires, got {x_strings}")
        if not entangle and (ansatz != "strong" or ranges is not None):
            raise ValueError("entangle=False removes the CNOTs of "
                             "StronglyEntanglingLayers; it applies to "
                             "ansatz='strong' with default ranges only")
        if readout not in ("single", "pairs", "padded"):
            raise ValueError(
                f"readout must be 'single', 'pairs' or 'padded', got '{readout}'")
        if ansatz not in ("strong", "basic"):
            raise ValueError(
                f"ansatz must be 'strong' or 'basic', got '{ansatz}'")
        if n_layers % n_uploads != 0:
            raise ValueError(
                f"n_layers ({n_layers}) must be divisible by n_uploads "
                f"({n_uploads}) so every encoding block gets equal depth - "
                f"otherwise the blocks are not comparable.")

        self.d = d
        self.n_layers = n_layers
        self.n_uploads = n_uploads
        self.readout = readout
        # Number of DISTINCT measured quantities, and the width handed to the
        # shared classifier. They differ only for "padded", which is the point.
        self.n_observables = d if readout == "single" else d + d * (d - 1) // 2
        self.out_dim = d if readout == "single" else d + d * (d - 1) // 2
        self.n_distinct = d if readout in ("single", "padded") else self.n_observables
        self.ansatz = ansatz

        # PARAMETER PARITY ACROSS ANSAETZE. StronglyEntanglingLayers stores
        # (L, d, 3); BasicEntanglerLayers stores (L', d). Setting L' = 3L gives
        # both exactly 3*L*d parameters at every d, so the two arms differ in
        # circuit STRUCTURE while the budget - the quantity this whole project
        # holds fixed - is identical.
        if ansatz == "strong":
            circuit_layers = n_layers
            weight_shape = (n_layers, d, 3)
        else:
            circuit_layers = 3 * n_layers
            weight_shape = (circuit_layers, d)

        self.circuit_layers = circuit_layers
        self.n_quantum_params = 3 * n_layers * d
        # Accessible frequency spectrum: {-R..R}^d, i.e. (2R+1)^d basis
        # functions. Set by the ENCODING, so it is the same for both ansaetze.
        self.spectrum_size = (2 * n_uploads + 1) ** d

        if circuit_layers % n_uploads != 0:
            raise ValueError(
                f"circuit_layers ({circuit_layers}) must be divisible by "
                f"n_uploads ({n_uploads})")
        layers_per_block = circuit_layers // n_uploads
        entangler = (qml.StronglyEntanglingLayers if ansatz == "strong"
                     else qml.BasicEntanglerLayers)

        if ranges is not None:
            ranges = tuple(int(r) for r in ranges)
            if ansatz != "strong":
                raise ValueError("ranges applies to StronglyEntanglingLayers only")
            if len(ranges) != circuit_layers:
                raise ValueError(f"ranges has {len(ranges)} entries; the circuit "
                                 f"has {circuit_layers} entangling layers")
            if d > 1 and not all(1 <= r <= d - 1 for r in ranges):
                raise ValueError(f"every range must lie in 1..{d - 1}, got {ranges}")
        self.ranges = ranges
        # The ranges each layer actually uses, in circuit order. Recorded so an
        # audit can compare circuits without re-deriving PennyLane's defaults.
        self.entangle = bool(entangle)
        if ansatz == "strong" and self.entangle:
            block = [(l % (d - 1)) + 1 if d > 1 else 0 for l in range(layers_per_block)]
            self.effective_ranges = ranges if ranges is not None else tuple(block * n_uploads)
        else:
            self.effective_ranges = None
        dev = qml.device(device_name, wires=d)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            for r in range(n_uploads):
                qml.AngleEmbedding(inputs, wires=range(d), rotation="Y")
                lo = r * layers_per_block
                if not entangle:
                    # Amendment 33, E3: exactly the rotations of
                    # StronglyEntanglingLayers - Rot(w[l,i,0], w[l,i,1], w[l,i,2])
                    # on wire i, layer by layer - with every CNOT removed.
                    for l in range(lo, lo + layers_per_block):
                        for i in range(d):
                            qml.Rot(weights[l, i, 0], weights[l, i, 1],
                                    weights[l, i, 2], wires=i)
                elif ranges is None:
                    entangler(weights[lo:lo + layers_per_block], wires=range(d))
                else:
                    entangler(weights[lo:lo + layers_per_block], wires=range(d),
                              ranges=ranges[lo:lo + layers_per_block])
            if x_strings is None:
                singles = [qml.expval(qml.PauliX(i)) for i in range(d)]
            else:
                singles = [qml.expval(qml.prod(*[qml.PauliX(w) for w in ws]) if len(ws) > 1
                                      else qml.PauliX(ws[0])) for ws in x_strings]
            if readout != "pairs":
                # "padded" is widened in forward(), not here: the extra columns
                # must carry no new information, so no new observable is measured.
                return singles
            pairs = [qml.expval(qml.PauliX(i) @ qml.PauliX(j))
                     for i in range(d) for j in range(i + 1, d)]
            return singles + pairs

        self.q_layer = qml.qnn.TorchLayer(
            circuit,
            {"weights": weight_shape},
            init_method={"weights": lambda t: nn.init.normal_(t, 0.0, init_std)},
        )
        if uniform_start:
            with torch.no_grad():
                w = self.q_layer.weights
                w.copy_(2 * math.pi * torch.special.ndtr(w.double() / init_std))

    def forward(self, z):
        v = self.q_layer(z)
        if self.readout == "padded":
            # Tile the d measured values up to the width of "pairs". Same
            # information, same classifier size - the control that separates
            # "more measurement" from "more classifier parameters".
            reps = -(-self.out_dim // self.d)          # ceil
            v = v.repeat(1, reps)[:, :self.out_dim]
        return v

    def quantum_parameters(self):
        return list(self.q_layer.parameters())

    def describe(self):
        """Reported in the manuscript's parity table."""
        return {
            "qubits": self.d,
            "ansatz": self.ansatz,
            "layers": self.n_layers,
            "circuit_layers": self.circuit_layers,
            "uploads": self.n_uploads,
            "quantum_params": self.n_quantum_params,
            "readout": self.readout,
            "n_observables": self.n_observables,
            "n_distinct_measurements": self.n_distinct,
            "out_dim": self.out_dim,
            "max_frequency": self.n_uploads,
            "spectrum_size": self.spectrum_size,
            # Present only when ranges were set explicitly, so the description
            # of every existing arm is unchanged.
            **({"entangling_ranges": list(self.ranges)} if self.ranges is not None else {}),
            # Present only for the circuit without CNOTs (Amendment 33, E3), so
            # the description of every existing arm is unchanged.
            **({"entangling": False} if not self.entangle else {}),
        }

    @torch.no_grad()
    def grad_variance(self):
        """Barren-plateau diagnostic. Call after backward()."""
        g = self.q_layer.weights.grad
        if g is None:
            return None
        return {"mean_abs": g.abs().mean().item(), "var": g.var().item()}


class VQCGainHead(VQCHead):
    """
    Amendment 46, part 3 (17 December 2026): the VQC with a trainable input gain.

        angle_i = g_i * x_i,  g_i trainable, starting at 1      24 + 4 = 28 parameters

    WHY. The matched head's first layer multiplies its inputs by trained weights,
    so it can make small inputs larger or large inputs smaller. The VQC turns its
    inputs into rotation angles directly; nothing it trains multiplies them, and
    later rotations cannot undo a change in the encoding angle's size.
    Hypothesis H: that is why the VQC responds more to input scale.

    WHY IT IS THE FAIR CONTROL. A subclass of VQCHead with every argument of
    quantum_vqc: the circuit and its 24 angles are drawn exactly as quantum_vqc
    draws them, and the gains are created afterwards with torch.ones, which takes
    no random draw. So for the same seed, at initialisation, this head computes
    exactly quantum_vqc's function, and the bottleneck and classifier get the
    same initial weights. The 4 extra parameters make it 28, not 24: it is never
    compared with the matched head on AUC, only with itself (scaled - unscaled
    projection), where the extra parameters sit on both sides of the difference.
    The gains train with the quantum learning rate (record of 18 December 2026,
    F6; BottleneckModel.param_groups routes "input_gain" there). With g_i > 1
    the angle can pass +-pi/2; that is part of what an input gain does.

    PREDICTION (Amendment 46, H-P2, written before any run): where the VQC
    responds more to scale than matched (part 1), this head's scaling effect is
    smaller than the VQC's: J = (gain scaled - gain unscaled) - (VQC scaled - VQC
    unscaled) has the opposite sign to the VQC's own effect, interval excluding 0.
    """

    def __init__(self, d: int, **kwargs):
        super().__init__(d, **kwargs)
        self.input_gain = nn.Parameter(torch.ones(d))

    def forward(self, z):
        return super().forward(z * self.input_gain)

    def describe(self):
        out = super().describe()
        out["input_gain"] = True
        out["params"] = self.n_quantum_params + self.d
        return out


def zero_angle_supports(d: int, ranges):
    """
    The inputs each single-qubit readout multiplies when every angle is zero (Amendment 55).

    At zero angles StronglyEntanglingLayers is its CNOTs alone: layer by layer, CNOT(i, (i + r) mod d) for
    i = 0..d-1. In the Heisenberg picture CNOT(c, t) sends X_c to X_c X_t and leaves X_t alone, so X_i becomes a
    product of X's, and on RY(x_j)|0> each X_j is worth sin x_j. Returns, per output, the set of inputs j whose
    sines it multiplies. At d = 4 and ranges (1, 2): {1,2,3,4}, {1,3,4}, {1,2}, {2,3} (counting from 1).
    """
    gates = [(i, (i + r) % d) for r in ranges for i in range(d)] if d > 1 else []
    out = []
    for i in range(d):
        s = {i}
        for c, t in reversed(gates):
            if c in s:
                s ^= {t}
        out.append(frozenset(s))
    return out


def unmixed_x_strings(d: int, ranges):
    """
    The X-strings that read sin x_i at zero angles: the inverse, over GF(2), of zero_angle_supports.
    (A product of X's evolves to the product of their images, and X^2 = 1, so supports add modulo 2; the map is
    invertible because the CNOTs are.)
    """
    sup = zero_angle_supports(d, ranges)
    rows = [[int(j in sup[i]) for j in range(d)] + [int(j == i) for j in range(d)] for i in range(d)]
    for c in range(d):
        p = next(r for r in range(c, d) if rows[r][c])
        rows[c], rows[p] = rows[p], rows[c]
        for r in range(d):
            if r != c and rows[r][c]:
                rows[r] = [a ^ b for a, b in zip(rows[r], rows[c])]
    return tuple(tuple(j for j in range(d) if rows[i][d + j]) for i in range(d))


class VQCUnmixedHead(VQCHead):
    """
    Amendment 55, part B (24 December 2026): quantum_vqc with another readout.

    WHY. The study starts the circuit's angles near zero. There its CNOTs turn the measured X_i into X-strings,
    so the four outputs are products of two to four sines, and a linear classifier can read almost nothing of the
    inputs from them. The circuit without CNOTs has outputs sin x_i. "No-CNOT beats the VQC" therefore mixes two
    differences: entangling gates, and what the readout sees at the start. This arm separates them.

    WHY IT IS THE FAIR CONTROL. A subclass of VQCHead with every argument of quantum_vqc: the same gates, every
    CNOT included, the same 24 angles drawn the same way (the readout takes no random draw), four outputs in
    [-1, 1], the same 81-function span. Only the measured operators change: X-strings that undo the CNOTs' action
    at zero angles, so output i starts as sin x_i.

    PREDICTIONS (written before any run). B-P1: unmixed - VQC > 0 at n = 5. B-P2: unmixed - no-CNOT inside
    +-0.01 at n = 5.
    """

    def __init__(self, d: int, n_layers: int = 2, **kwargs):
        ranges = tuple((l % (d - 1)) + 1 if d > 1 else 0 for l in range(n_layers))
        strings = unmixed_x_strings(d, ranges)
        super().__init__(d, n_layers=n_layers, x_strings=strings, **kwargs)
        assert self.effective_ranges == ranges, (self.effective_ranges, ranges)
        self.x_strings = strings

    def describe(self):
        out = super().describe()
        out["x_strings"] = [list(ws) for ws in self.x_strings]
        return out
