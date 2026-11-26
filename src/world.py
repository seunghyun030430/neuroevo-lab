"""Procedural 2D world with SDF obstacles, shared food, and periodic toxicity flips."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .constants import CELL, FLIP_PERIOD, G, K_TYPES, N_FOOD, OBSTACLE_FRAC, WSIZE

BASE_VALUES = np.array([1.0, 0.6, -1.0, -0.6], np.float32)


def _perlin(n, res, rng):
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


def _fractal(rng, octaves=3, base=4, persistence=0.5):
    out, amp, res = np.zeros((G, G)), 1.0, base
    for _ in range(octaves):
        out += amp * _perlin(G, res, rng)
        amp *= persistence
        res *= 2
    return out


def make_tables(rng, n_tables):
    """Sequence of random value assignments; consecutive tables differ in toxic set."""
    tabs = [rng.permutation(BASE_VALUES)]
    while len(tabs) < n_tables:
        t = rng.permutation(BASE_VALUES)
        if not np.array_equal(t < 0, tabs[-1] < 0):
            tabs.append(t)
    return np.ascontiguousarray(np.stack(tabs), dtype=np.float32)


def make_world(seed, T=15000, flip_period=FLIP_PERIOD, obstacle_frac=OBSTACLE_FRAC):
    """Build a deterministic shared world for multi-agent survival."""
    rng = np.random.default_rng(seed)
    occ = np.zeros((G, G), dtype=bool)
    if obstacle_frac > 0.0:
        noise = _fractal(rng, octaves=3, base=4, persistence=0.5)
        occ = noise > np.quantile(noise, 1.0 - obstacle_frac)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    sdf = (distance_transform_edt(~occ) - distance_transform_edt(occ)) * CELL

    free = np.argwhere(sdf > 1.0)
    pick = free[rng.integers(len(free), size=N_FOOD)]
    food_pos = ((pick[:, ::-1] + rng.uniform(-0.4, 0.4, (N_FOOD, 2))) * CELL).astype(np.float32)
    food_type = rng.integers(0, K_TYPES, size=N_FOOD, dtype=np.int32)

    n_tables = max(2, T // max(flip_period, 1) + 2)
    tables = make_tables(rng, n_tables)

    return dict(
        sdf=np.ascontiguousarray(sdf, dtype=np.float32),
        occ=occ,
        food_pos=np.ascontiguousarray(food_pos, dtype=np.float32),
        food_type=np.ascontiguousarray(food_type, dtype=np.int32),
        tables=tables,
        flip_period=int(flip_period),
        seed=int(seed),
    )


def sample_spawns(sdf, n, seed):
    """Sample n valid spawn positions (x, y, heading) away from obstacles."""
    rng = np.random.default_rng(seed)
    safe = np.argwhere(sdf > 2.0)
    pick = safe[rng.integers(len(safe), size=n)]
    xs = (pick[:, 1] * CELL).astype(np.float32)
    ys = (pick[:, 0] * CELL).astype(np.float32)
    hds = rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
    return xs, ys, hds
