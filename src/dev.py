"""Ultra-minimal 2D-grid developmental recipe: 15 floats total.

No hardcoded cell types, no named traits, no separate wiring matrix.
Each cell holds only 2 continuous values (u, v) in [-1, 1].
A single 3x4 linear rule + 3 biases maps [|gx|, gy, nbr_u, nbr_v] -> [grow, u, v].
Adjacent cells connect with weight w_ij = u_i * v_j (0 extra wiring parameters).
"""
from dataclasses import dataclass, field

import numpy as np

GRID_N = 15
DEV_STEPS = 10
MAX_CELLS = 40


@dataclass
class DevDNA:
    """Minimal developmental genome: 15 floats (W: 3x4 = 12, b: 3)."""
    W: np.ndarray        # (3, 4): rows=[grow, u, v], cols=[|gx|, gy, nbr_u, nbr_v]
    b: np.ndarray        # (3,)
    sigma: float = 0.2
    # Life-history genes (raw, unbounded), outside the 15 developmental params:
    # [repair investment, damage share passed to offspring]. Read only by the
    # embodied world's damage-aging mode (src/embodied.py); 0 maps to the midpoint.
    lh: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))

    @property
    def n_params(self):
        return self.W.size + self.b.size  # 15


def random_dna(seed=0):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((3, 4)) * 1.1).astype(np.float32)
    b = (rng.standard_normal(3) * 0.4).astype(np.float32)
    # Drawn after W and b so adding life-history genes left W and b unchanged per seed
    lh = (rng.standard_normal(2) * 0.5).astype(np.float32)
    return DevDNA(W=W, b=b, sigma=0.2, lh=lh)


def mutate_dna(dna: DevDNA, seed=0, p_mut=0.35):
    rng = np.random.default_rng(seed)
    new_sigma = float(np.clip(dna.sigma * np.exp(0.2 * rng.standard_normal()), 0.02, 0.8))

    def _mut(arr):
        mask = rng.random(arr.shape) < p_mut
        noise = rng.standard_normal(arr.shape).astype(np.float32) * new_sigma
        return (arr + mask * noise).astype(np.float32)

    W, b = _mut(dna.W), _mut(dna.b)
    # Mutated last so W, b and sigma consume the RNG exactly as before life-history genes
    return DevDNA(W=W, b=b, sigma=new_sigma, lh=_mut(dna.lh))


def develop(dna: DevDNA, grid_n=GRID_N, steps=DEV_STEPS, bilateral=True, max_cells=MAX_CELLS):
    """Grow a 2D organism from 1 zygote cell using 15 DNA floats."""
    c = (grid_n - 1) / 2.0
    yy, xx = np.mgrid[0:grid_n, 0:grid_n].astype(np.float32)
    gx = np.abs((xx - c) / c) if bilateral else (xx - c) / c
    gy = (yy - c) / c

    alive = np.zeros((grid_n, grid_n), dtype=np.bool_)
    state = np.zeros((grid_n, grid_n, 2), dtype=np.float32)  # (u, v)

    mid = grid_n // 2
    alive[mid, mid] = True
    history = [(alive.copy(), state.copy())]
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for _ in range(steps):
        new_alive = alive.copy()
        new_state = state.copy()
        alive_count = int(alive.sum())

        cands = []
        for y in range(grid_n):
            for x in range(grid_n):
                n_alive = 0
                nu = 0.0
                nv = 0.0
                for dy, dx in nbrs:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < grid_n and 0 <= nx < grid_n and alive[ny, nx]:
                        n_alive += 1
                        nu += state[ny, nx, 0]
                        nv += state[ny, nx, 1]
                if not alive[y, x] and n_alive == 0:
                    continue
                if n_alive > 0:
                    nu /= n_alive
                    nv /= n_alive
                inp = np.array([gx[y, x], gy[y, x], nu, nv], dtype=np.float32)
                out = dna.W @ inp + dna.b
                grow = float(out[0])
                uv = np.tanh(out[1:])
                cands.append((grow, y, x, uv, bool(alive[y, x])))

        cands.sort(key=lambda item: (-item[0], abs(item[2] - mid), item[1], item[2]))
        for grow, y, x, uv, was_alive in cands:
            if was_alive:
                new_state[y, x] = uv
            elif grow > 0.0 and alive_count < max_cells:
                new_alive[y, x] = True
                new_state[y, x] = uv
                alive_count += 1

        alive = new_alive
        state = new_state
        history.append((alive.copy(), state.copy()))

    coords = np.argwhere(alive)
    id_map = np.full((grid_n, grid_n), -1, dtype=np.int32)
    cells = []
    for idx, (y, x) in enumerate(coords):
        id_map[y, x] = idx
        cells.append(dict(id=idx, x=int(x), y=int(y), u=float(state[y, x, 0]), v=float(state[y, x, 1])))

    # Local neighbor wiring: w_ij = u_i * v_j (0 extra DNA params)
    edges = []
    for cell in cells:
        i, x, y, ui = cell["id"], cell["x"], cell["y"], cell["u"]
        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < grid_n and 0 <= nx < grid_n:
                j = int(id_map[ny, nx])
                if j >= 0:
                    w = ui * cells[j]["v"]
                    if abs(w) > 0.05:
                        edges.append(dict(src=i, dst=j, weight=float(w)))

    return dict(history=history, cells=cells, edges=edges, grid_n=grid_n)
