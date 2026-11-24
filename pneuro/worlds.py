"""Procedural world generation and train / OOD scenario definitions.

Every world differs in terrain (Perlin height, friction, obstacles -> SDF),
climate (latitudinal + noisy + altitude-lapse temperature field, seasonal cycle)
and resources (density, regrowth, which colours/shapes are nutritious or toxic,
and whether/when that mapping reverses mid-life).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .constants import (CELL, G, HSCALE, K_TYPES, NF_MAX, NWP, W_FLIP0, W_FLIPP, W_ICEMAG,
                        W_ICET, W_METAB, W_NFOOD, W_REGIME, W_REGROW, W_SAMP, W_SH, W_SPER,
                        W_SPH, W_SX, W_SY, W_TOFF, W_TOXM, WSIZE)

# Food visuals: RGB + shape. Shape alone does not predict value; colour does
# (until the mapping is reversed).
PALETTE = np.array([
    [0.90, 0.20, 0.20, 0.0],   # red   circle
    [0.95, 0.65, 0.10, 1.0],   # amber square
    [0.20, 0.40, 0.95, 0.0],   # blue  circle
    [0.20, 0.85, 0.30, 1.0],   # green square
], np.float32)
BASE_VALUES = np.array([1.0, 0.6, -1.0, -0.6], np.float32)   # regime A; regime B = negated
# Target training distribution: start in regime A with prob P_PRIOR, reverse mid-life with
# prob P_FLIP. At 0.5 / 0.5 no fixed food preference beats chance, so discrimination
# must be learned within each life. evolve.py anneals towards these values from a
# fixed mapping (1.0 / 0.0), which is the stepping stone evolution needs.
P_PRIOR = 0.5
P_FLIP = 0.5

SCENARIOS = ["train", "reversed_start", "ood_ice_age", "ood_toxic_sparse", "ood_frequent_flip",
             "ood_novel_mapping", "ood_rugged", "ood_combined"]
SCENARIO_LABELS = {
    "train": "In-distribution",
    "reversed_start": "Reversed start",
    "ood_ice_age": "Ice age",
    "ood_toxic_sparse": "Toxic & sparse",
    "ood_frequent_flip": "Frequent reversals",
    "ood_novel_mapping": "Novel value mapping",
    "ood_rugged": "Rugged terrain",
    "ood_combined": "Extreme combined",
}


# ------------------------------------------------------------------ noise
def _perlin(n, res, rng):
    """2-D gradient (Perlin) noise on an n x n grid with res x res lattice cells."""
    d = n // res
    grid = (np.mgrid[0:n, 0:n].transpose(1, 2, 0) / d) % 1
    ang = 2 * np.pi * rng.random((res + 1, res + 1))
    grad = np.dstack((np.cos(ang), np.sin(ang))).repeat(d, 0).repeat(d, 1)
    g00, g10 = grad[:-d, :-d], grad[d:, :-d]
    g01, g11 = grad[:-d, d:], grad[d:, d:]
    gx, gy = grid[..., 0], grid[..., 1]
    n00 = gx * g00[..., 0] + gy * g00[..., 1]
    n10 = (gx - 1) * g10[..., 0] + gy * g10[..., 1]
    n01 = gx * g01[..., 0] + (gy - 1) * g01[..., 1]
    n11 = (gx - 1) * g11[..., 0] + (gy - 1) * g11[..., 1]
    fade = lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3
    tx, ty = fade(gx), fade(gy)
    n0 = n00 * (1 - tx) + tx * n10
    n1 = n01 * (1 - tx) + tx * n11
    return np.sqrt(2) * ((1 - ty) * n0 + ty * n1)


def fractal(rng, octaves=4, base=2, persistence=0.5):
    out, amp, res = np.zeros((G, G)), 1.0, base
    for _ in range(octaves):
        out += amp * _perlin(G, res, rng)
        amp *= persistence
        res *= 2
    return out


def _norm01(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


# ------------------------------------------------------------------ scenarios
def sample_params(rng, scenario="train", p_prior=P_PRIOR, p_flip=P_FLIP):
    p = dict(
        rough=rng.uniform(0.3, 1.0), obstacle=rng.uniform(0.0, 0.12), fric_max=rng.uniform(0.2, 0.6),
        temp_lat=rng.uniform(-0.6, 0.6), temp_noise=0.3, lapse=rng.uniform(0.3, 0.8),
        temp_off=rng.uniform(-0.3, 0.3), season_amp=rng.uniform(0.0, 0.5),
        season_per=rng.uniform(200, 600), season_phase=rng.uniform(0, 2 * np.pi),
        n_food=int(rng.integers(70, 121)), regrow=rng.uniform(60, 160),
        type_probs=np.full(K_TYPES, 0.25),
        regime=0 if rng.random() < p_prior else 1,
        flip0=int(rng.integers(150, 351)) if rng.random() < p_flip else -1, flipp=10 ** 6,
        ice_t=-1.0, ice_mag=0.0, metab=1.0, toxm=1.0, tables=None,
    )
    if scenario == "train":
        pass
    elif scenario == "reversed_start":
        # in-life learning probe: always start against the prior (regime B), never flip.
        # A memoryless policy can only follow the prior here (toxic ratio stays high);
        # a falling toxic ratio over the lifetime is learning from experience.
        p.update(regime=1, flip0=-1)
    elif scenario == "ood_ice_age":
        p.update(ice_t=120.0, ice_mag=-0.8, season_amp=0.15)
    elif scenario == "ood_toxic_sparse":
        good = int(rng.integers(K_TYPES))
        tab = np.full(K_TYPES, -0.8, np.float32); tab[good] = 1.0
        p.update(n_food=int(rng.integers(20, 31)), regrow=rng.uniform(300, 400),
                 tables=np.stack([tab, tab]), flip0=-1, toxm=1.25)
    elif scenario == "ood_frequent_flip":
        p.update(flip0=100, flipp=100)
    elif scenario == "ood_novel_mapping":
        seen = {tuple(BASE_VALUES), tuple(-BASE_VALUES)}
        tabs = []
        while len(tabs) < 2:
            t = rng.permutation(BASE_VALUES)
            if tuple(t) not in seen:
                seen.add(tuple(t)); tabs.append(t)
        p.update(tables=np.stack(tabs), flip0=int(rng.integers(150, 351)))
    elif scenario == "ood_rugged":
        p.update(rough=rng.uniform(1.6, 2.0), obstacle=rng.uniform(0.2, 0.25),
                 fric_max=rng.uniform(0.7, 0.85))
    elif scenario == "ood_combined":
        good = int(rng.integers(K_TYPES))
        tab = np.full(K_TYPES, -0.8, np.float32); tab[good] = 1.0
        p.update(ice_t=150.0, ice_mag=-0.7, season_amp=0.1,
                 n_food=int(rng.integers(25, 36)), regrow=rng.uniform(250, 350),
                 tables=np.stack([tab, tab]), flip0=-1,
                 rough=rng.uniform(1.4, 1.8), obstacle=rng.uniform(0.15, 0.2),
                 fric_max=rng.uniform(0.6, 0.8))
    else:
        raise ValueError(scenario)
    return p


def make_world(rng, scenario="train", **kw):
    p = sample_params(rng, scenario, **kw)
    # terrain
    hgt = _norm01(fractal(rng, 5, 2, 0.5)) * HSCALE * p["rough"]
    fric = _norm01(fractal(rng, 4, 4, 0.6)) * p["fric_max"]
    occ_noise = fractal(rng, 3, 4, 0.5)
    occ = np.zeros((G, G), bool)
    if p["obstacle"] > 0:
        occ = occ_noise > np.quantile(occ_noise, 1 - p["obstacle"])
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    sdf = (distance_transform_edt(~occ) - distance_transform_edt(occ)) * CELL
    # climate
    yy = np.linspace(-1, 1, G)[:, None] * np.ones((1, G))
    tbase = (p["temp_lat"] * yy + p["temp_noise"] * fractal(rng, 3, 2, 0.5)
             - p["lapse"] * hgt / HSCALE + 0.3)
    # resources
    free = np.argwhere(sdf > 1.0)
    nf = min(p["n_food"], NF_MAX)
    pick = free[rng.integers(len(free), size=nf)]
    food_init = np.zeros((NF_MAX, 2), np.float32)
    food_init[:nf] = (pick[:, ::-1] + rng.uniform(-0.4, 0.4, (nf, 2))) * CELL
    food_type = np.zeros(NF_MAX, np.int32)
    food_type[:nf] = rng.choice(K_TYPES, nf, p=p["type_probs"])
    if p["tables"] is None:
        a = BASE_VALUES.copy()
        tabs = np.stack([a, -a]) if p["regime"] == 0 else np.stack([-a, a])
    else:
        tabs = p["tables"]
    # start position
    safe = np.argwhere(sdf > 2.5)
    sy, sx = safe[rng.integers(len(safe))]
    wp = np.zeros(NWP, np.float32)
    wp[W_NFOOD] = nf; wp[W_REGROW] = p["regrow"]; wp[W_TOFF] = p["temp_off"]
    wp[W_SAMP] = p["season_amp"]; wp[W_SPER] = p["season_per"]; wp[W_SPH] = p["season_phase"]
    wp[W_REGIME] = 0  # tables[0] is always the starting table
    wp[W_FLIP0] = p["flip0"]; wp[W_FLIPP] = p["flipp"]
    wp[W_ICET] = p["ice_t"]; wp[W_ICEMAG] = p["ice_mag"]
    wp[W_SX] = sx * CELL; wp[W_SY] = sy * CELL; wp[W_SH] = rng.uniform(-np.pi, np.pi)
    wp[W_METAB] = p["metab"]; wp[W_TOXM] = p["toxm"]
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    return dict(hgt=f32(hgt), fric=f32(fric), sdf=f32(sdf), tbase=f32(tbase), occ=occ,
                wp=wp, food_init=food_init, food_type=food_type,
                type_vis=PALETTE.copy(), type_val=f32(tabs),
                seed=int(rng.integers(1, 2 ** 31 - 1)))


def make_worlds(seed, n, scenario="train", **kw):
    rng = np.random.default_rng(seed)
    ws = [make_world(rng, scenario, **kw) for _ in range(n)]
    keys = ["hgt", "fric", "sdf", "tbase", "occ", "wp", "food_init", "food_type", "type_vis", "type_val"]
    out = {k: np.ascontiguousarray(np.stack([w[k] for w in ws])) for k in keys}
    out["seeds"] = np.array([w["seed"] for w in ws], np.int64)
    out["scenario"] = scenario
    return out
