"""
The nested bootstrap's AUCs and clinical metrics, computed faster with the SAME numbers.

WHY IT GIVES THE SAME NUMBERS
-----------------------------
A bootstrap draw repeats and drops test images. 13_family_table.auc_batch gathers the drawn images and ranks them
again for every seed, class and draw. The order of the images by score does not change between draws, only how often
each image is drawn. So the images are sorted once, and a draw is a vector of counts w. In a group of tied scores
with count m, c images before it and p of them positive, every image has average rank c + (m + 1) / 2, so the sum of
the positives' ranks is the sum over groups of p (2c + m + 1) / 2. It is computed in whole numbers and halved, and
auc_batch's own rank sum is a sum of halves far below 2**53, hence exact too. The rest of the formula is evaluated
as auc_batch evaluates it. The two results are equal to the last bit, not merely close.

The clinical metrics gather per-image values that were computed once, in the drawn order, and add them up with the
same calls as clinical_metrics.metrics, so rounding is the same too.

WHY IT IS STILL CHECKED
-----------------------
Every cell of every analysis compares the observed value and its first draws with the original code and stops if one
bit differs. If numba is missing or a score is NaN, the original code is used.
"""
import numpy as np

try:
    import numba
except Exception:                                                              # the original code is then used
    numba = None

N_CHECK = 3                     # draws of every cell compared with the original code


def _kernel():
    @numba.njit(cache=False, nogil=True)
    def rank_sums(order, pos, last, w, use, out):
        """out[s, c] = twice the sum of the positives' average ranks in the draw with counts w, for the seeds used."""
        S, C, N = order.shape
        for s in range(S):
            if not use[s]:
                continue
            for c in range(C):
                acc = before = m = p = np.int64(0)
                for k in range(N):
                    wk = np.int64(w[order[s, c, k]])
                    m += wk
                    p += wk * np.int64(pos[s, c, k])
                    if last[s, c, k]:
                        acc += p * (2 * before + m + 1)
                        before += m
                        m = p = np.int64(0)
                out[s, c] = acc
    return rank_sums


_K = None


class FastAuc:
    """AUC per seed for one arm of one cell; .draw(idx, ss) equals auc_batch(y[idx], P[ss][:, idx])."""

    def __init__(self, y, P):
        global _K
        if _K is None:
            _K = _kernel()
        S, N, C = P.shape
        self.y, self.S, self.N, self.C = y, S, N, C
        cls = [1] if C == 2 else list(range(C))
        Q = np.stack([P[:, :, c] for c in cls], 1)                             # [S, classes, N]
        order = np.argsort(Q, axis=2, kind="stable")
        srt = np.take_along_axis(Q, order, 2)
        self.last = np.ones(srt.shape, np.bool_)
        self.last[:, :, :-1] = srt[:, :, 1:] != srt[:, :, :-1]
        self.order = order.astype(np.int32)
        self.pos = np.stack([(y == c)[order[:, i]] for i, c in enumerate(cls)], 1).astype(np.int8)
        self.cls = cls

    def draw(self, idx, ss):
        N, C = len(idx), self.C
        counts = np.bincount(self.y[idx], minlength=C)
        if C == 2:
            npos = int(counts[1])
            if npos == 0 or N - npos == 0:
                return np.full(len(ss), np.nan)
        elif (counts == 0).any():
            return np.full(len(ss), np.nan)
        use = np.zeros(self.S, np.bool_)
        use[ss] = True
        twice = np.zeros((self.S, len(self.cls)), np.int64)
        _K(self.order, self.pos, self.last, np.bincount(idx, minlength=self.N).astype(np.int32), use, twice)
        R = (twice / 2.0)[ss]
        if C == 2:
            return (R[:, 0] - npos * (npos + 1) / 2) / (npos * (N - npos))
        out = np.empty((len(ss), C))
        for c in range(C):
            npos = counts[c]
            out[:, c] = (R[:, c] - npos * (npos + 1) / 2) / (npos * (N - npos))
        return out.mean(1)


def warm():
    """Compile once, before worker processes are forked."""
    if numba is not None:
        y = np.array([0, 1])
        FastAuc(y, np.array([[[0.5, 0.5], [0.4, 0.6]]], np.float32)).draw(np.arange(2), np.arange(1))


def prepare_auc(cell):
    """tag -> FastAuc, or None where the original code must be used."""
    if numba is None or any(not np.isfinite(a).all() for a in cell["arms"].values()):
        return None
    return {t: FastAuc(cell["y"], a) for t, a in cell["arms"].items()}


class FastClinical:
    """clinical_metrics.metrics for one arm of one cell, with everything per image computed once."""

    def __init__(self, y, P, dataset, pos, n_bins):
        S, N, C = P.shape
        self.y, self.C, self.nb = y, C, n_bins
        self.p = pos.get(dataset)
        self.pred = P.argmax(-1)
        onehot = np.eye(C, dtype=np.float64)[y]
        self.brier = ((P.astype(np.float64) - onehot) ** 2).sum(-1)
        self.conf = P.max(-1).astype(np.float64)
        self.bins = np.minimum((self.conf * n_bins).astype(int), n_bins - 1)

    def draw(self, idx, ss, nanmean):
        u, back = np.unique(ss, return_inverse=True)                           # a seed drawn twice is computed once
        y, S, N, C = self.y[idx], len(u), len(idx), self.C
        # [u][:, idx], as the original gathers: the memory order decides the order in which numpy adds, hence the rounding
        pred, conf, bins = self.pred[u][:, idx], self.conf[u][:, idx], self.bins[u][:, idx]
        brier = self.brier[u][:, idx].mean(-1)
        off = bins + (np.arange(S) * self.nb)[:, None]
        hits = np.bincount(off.ravel(), weights=(pred == y).ravel(), minlength=S * self.nb).reshape(S, self.nb)
        ece = np.zeros(S)
        for b in range(self.nb):
            ece += np.abs(hits[:, b] - (conf * (bins == b)).sum(1)) / N
        conf_m = np.bincount((pred + C * y + C * C * np.arange(S)[:, None]).ravel(),
                             minlength=S * C * C).reshape(S, C, C)            # [seed, true, predicted]
        n_c = conf_m[0].sum(1)
        tp = np.einsum("scc->sc", conf_m)
        fp, fn = conf_m.sum(1) - tp, conf_m.sum(2) - tp
        rec = np.full((S, C), np.nan)
        for c in range(C):
            if n_c[c]:
                rec[:, c] = tp[:, c] / n_c[c]
        den = 2 * tp + fp + fn
        f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)
        sens = spec = np.full(S, np.nan)
        if self.p is not None:
            sens, spec = rec[:, self.p], rec[:, 1 - self.p]
        return np.stack([sens, spec, nanmean(rec, 1), nanmean(f1, 1), ece, brier], axis=1)[back]


def same(a, b):
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
