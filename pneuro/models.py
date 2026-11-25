"""Architecture specs: flat parameter layout (offsets) shared with the Numba kernels."""
from dataclasses import dataclass, field

import numpy as np

from .constants import (ARCH_GRU, ARCH_MLP, ARCH_MLP_HEBB, ARCH_PYR, ARCH_PYR_ADD,
                        ARCH_PYR_HEBB, DE, DI, D_IN, N_OUT)

ARCH_IDS = {"mlp": ARCH_MLP, "mlp_small": ARCH_MLP, "gru": ARCH_GRU, "pyr": ARCH_PYR,
            "pyr_hebb": ARCH_PYR_HEBB, "pyr_add": ARCH_PYR_ADD, "mlp_hebb": ARCH_MLP_HEBB}

DEFAULT_SIZES = {
    "mlp": dict(H=24),
    "mlp_small": dict(H=16),   # size-matched control for the pyramidal cores (~1.4k params)
    "mlp_hebb": dict(H=24),
    "gru": dict(H=12),
    "pyr": dict(N=16, B=4, K=12),
    "pyr_hebb": dict(N=16, B=4, K=12),
    "pyr_add": dict(N=16, B=4, K=12),
}

LABELS = {
    "mlp": "Point-neuron MLP",
    "mlp_small": "Point-neuron MLP (size-matched)",
    "gru": "GRU (recurrent)",
    "pyr": "Pyramidal (BAC gating)",
    "pyr_hebb": "Pyramidal + Hebbian",
    "pyr_add": "Pyramidal (additive ablation)",
    "mlp_hebb": "Point-neuron MLP + Hebbian",
}


@dataclass
class ArchSpec:
    name: str
    arch_id: int
    dims: np.ndarray            # int64[6]: De, Di, H, N, B, K
    off: np.ndarray             # int64[16]: parameter block offsets
    mask: np.ndarray            # int32[N,B,K]: basal branch -> external input index
    parts: list = field(default_factory=list)  # [(name, shape, offset)]
    n_params: int = 0

    def unpack(self, p):
        return {n: p[o:o + int(np.prod(s))].reshape(s) for n, s, o in self.parts}


def _parts(name, H=0, N=0, B=0, K=0):
    D = D_IN
    if name in ("mlp", "mlp_small", "mlp_hebb"):
        parts = [("W1", (H, D)), ("b1", (H,)), ("W2", (H, H)), ("b2", (H,)),
                 ("Wo", (N_OUT, H)), ("bo", (N_OUT,))]
        if name == "mlp_hebb":   # same plasticity parameters as pyr_hebb, per hidden-1 unit
            parts += [("alpha", (H,)), ("Wm", (H, DI)), ("bm", (H,)), ("eta", (1,))]
        return parts
    if name == "gru":
        return [("Wz", (H, D)), ("Uz", (H, H)), ("bz", (H,)),
                ("Wr", (H, D)), ("Ur", (H, H)), ("br", (H,)),
                ("Wh", (H, D)), ("Uh", (H, H)), ("bh", (H,)),
                ("Wo", (N_OUT, H)), ("bo", (N_OUT,))]
    parts = [("Wb", (N, B, K)), ("bb", (N, B)), ("cb", (N, B)), ("bs", (N,)),
             ("Wa", (N, DI + N)), ("ba", (N,)), ("beta", (N,)),
             ("Wo", (N_OUT, N)), ("bo", (N_OUT,))]
    if name == "pyr_hebb":
        parts += [("alpha", (N, B)), ("Wm", (N, DI)), ("bm", (N,)), ("eta", (1,))]
    return parts


def build_spec(name, mask_seed=1234, **sizes):
    sz = dict(DEFAULT_SIZES[name])
    sz.update(sizes)
    H = sz.get("H", 0); N = sz.get("N", 0); B = sz.get("B", 0); K = sz.get("K", 0)
    parts = _parts(name, H, N, B, K)
    off = np.zeros(16, np.int64)
    out, o = [], 0
    for i, (n, s) in enumerate(parts):
        off[i] = o
        out.append((n, s, o))
        o += int(np.prod(s))
    off[len(parts):] = o
    if N > 0:
        # Each basal branch samples K distinct external inputs (sparse, clustered-free
        # random wiring as in Poirazi's two-layer neuron). Fixed across evolution.
        rng = np.random.default_rng(mask_seed)
        mask = np.stack([np.stack([rng.choice(DE, K, replace=False) for _ in range(B)])
                         for _ in range(N)]).astype(np.int32)
    else:
        mask = np.zeros((1, 1, 1), np.int32)
    dims = np.array([DE, DI, H, N, B, K], np.int64)
    return ArchSpec(name, ARCH_IDS[name], dims, off, mask, out, o)


def init_params(spec, rng, scale=0.1):
    return (rng.standard_normal(spec.n_params) * scale).astype(np.float32)
