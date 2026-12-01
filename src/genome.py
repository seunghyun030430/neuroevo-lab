"""Ultra-minimal 2D-grid developmental recipe: 15 floats total.

No hardcoded cell types, no named traits, no separate wiring matrix.
Each cell holds only 2 continuous values (u, v) in [-1, 1].
A single 3x4 linear rule + 3 biases maps [|gx|, gy, nbr_u, nbr_v] -> [grow, u, v].
Adjacent cells connect with weight w_ij = u_i * v_j (0 extra wiring parameters).
"""
from dataclasses import dataclass
import math

import numba as nb
import numpy as np

GRID_N = 15
GROWTH_STEPS = 10
MAX_CELLS = 40


@dataclass
class Genome:
    """Minimal developmental genome: 15 floats (W: 3x4 = 12, b: 3).

    diet is a separate ecological trait outside the developmental recipe: the logit of the
    carnivory c = 1 / (1 + exp(-diet)). It acts only under a diet trade-off (src/embodied.py
    DIET_Q > 0); otherwise it is a neutral marker that mutates like the other genes."""
    W: np.ndarray        # (3, 4): rows=[grow, u, v], cols=[|gx|, gy, nbr_u, nbr_v]
    b: np.ndarray        # (3,)
    sigma: float = 0.2
    diet: float = 0.0

    @property
    def n_params(self):
        return self.W.size + self.b.size  # 15


def random_genome(seed=0):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((3, 4)) * 1.1).astype(np.float32)
    b = (rng.standard_normal(3) * 0.4).astype(np.float32)
    # drawn after W and b, so random bodies are the same as before the diet trait; founders spread
    # over carnivory (c from about 0.05 to 0.95), since a steep trade-off starves a c = 0.5 start
    diet = float(rng.standard_normal() * 1.5)
    return Genome(W=W, b=b, sigma=0.2, diet=diet)


def mutate_genome(genome: Genome, seed=0, p_mut=0.35):
    rng = np.random.default_rng(seed)
    new_sigma = float(np.clip(genome.sigma * np.exp(0.2 * rng.standard_normal()), 0.02, 0.8))

    def _mut(arr):
        mask = rng.random(arr.shape) < p_mut
        noise = rng.standard_normal(arr.shape).astype(np.float32) * new_sigma
        return (arr + mask * noise).astype(np.float32)

    W, b = _mut(genome.W), _mut(genome.b)
    # drawn after W and b, so the developmental genes mutate exactly as before the diet trait
    diet = float(genome.diet + (rng.random() < p_mut) * rng.standard_normal() * new_sigma)
    return Genome(W=W, b=b, sigma=new_sigma, diet=diet)


@nb.njit(cache=True)
def _cand_before(a_grow, a_dx, a_y, a_x, b_grow, b_dx, b_y, b_x):
    """Sort order of growth candidates: higher grow, then nearer the midline, then y, then x."""
    if a_grow != b_grow:
        return a_grow > b_grow
    if a_dx != b_dx:
        return a_dx < b_dx
    if a_y != b_y:
        return a_y < b_y
    return a_x < b_x


@nb.njit(cache=True)
def _grow_kernel(W, b, grid_n, steps, bilateral, max_cells):
    """Compiled growth loop of develop(): alive / state grids for steps 0..steps.

    Same arithmetic as _develop_reference: neighbour means accumulate and divide in float32
    (the reference adds float32 values to a Python 0.0, which stays float32); the linear rule W @ inp + b accumulates in float64 in index
    order and is rounded to float32; tanh runs in float64 (libm, portable) and is rounded to
    float32 (numpy's own float32 tanh differs from libm's by an ulp at times)."""
    c = (grid_n - 1) / 2.0
    c32 = np.float32(c)
    gx = np.empty((grid_n, grid_n), np.float32)
    gy = np.empty((grid_n, grid_n), np.float32)
    for y in range(grid_n):
        for x in range(grid_n):
            vx = (np.float32(x) - c32) / c32
            gx[y, x] = abs(vx) if bilateral else vx
            gy[y, x] = (np.float32(y) - c32) / c32
    alive_h = np.zeros((steps + 1, grid_n, grid_n), np.bool_)
    state_h = np.zeros((steps + 1, grid_n, grid_n, 2), np.float32)
    mid = grid_n // 2
    alive_h[0, mid, mid] = True
    dys = (-1, 1, 0, 0)
    dxs = (0, 0, -1, 1)
    n_cells = grid_n * grid_n
    c_grow = np.empty(n_cells, np.float64)
    c_y = np.empty(n_cells, np.int64)
    c_x = np.empty(n_cells, np.int64)
    c_u = np.empty(n_cells, np.float32)
    c_v = np.empty(n_cells, np.float32)
    c_alive = np.empty(n_cells, np.bool_)
    perm = np.empty(n_cells, np.int64)
    inp = np.empty(4, np.float32)
    for t in range(steps):
        alive = alive_h[t]
        state = state_h[t]
        new_alive = alive_h[t + 1]
        new_state = state_h[t + 1]
        new_alive[:, :] = alive
        new_state[:, :, :] = state
        alive_count = 0
        for y in range(grid_n):
            for x in range(grid_n):
                if alive[y, x]:
                    alive_count += 1
        nc = 0
        for y in range(grid_n):
            for x in range(grid_n):
                n_alive = 0
                nu = np.float32(0.0)
                nv = np.float32(0.0)
                for k in range(4):
                    ny = y + dys[k]
                    nx = x + dxs[k]
                    if 0 <= ny < grid_n and 0 <= nx < grid_n and alive[ny, nx]:
                        n_alive += 1
                        nu += state[ny, nx, 0]
                        nv += state[ny, nx, 1]
                if not alive[y, x] and n_alive == 0:
                    continue
                if n_alive > 0:
                    nu /= np.float32(n_alive)
                    nv /= np.float32(n_alive)
                inp[0] = gx[y, x]
                inp[1] = gy[y, x]
                inp[2] = nu
                inp[3] = nv
                o0 = 0.0
                o1 = 0.0
                o2 = 0.0
                for j in range(4):
                    o0 += np.float64(W[0, j]) * np.float64(inp[j])
                    o1 += np.float64(W[1, j]) * np.float64(inp[j])
                    o2 += np.float64(W[2, j]) * np.float64(inp[j])
                c_grow[nc] = np.float64(np.float32(o0 + np.float64(b[0])))
                c_u[nc] = np.float32(math.tanh(np.float64(np.float32(o1 + np.float64(b[1])))))
                c_v[nc] = np.float32(math.tanh(np.float64(np.float32(o2 + np.float64(b[2])))))
                c_y[nc] = y
                c_x[nc] = x
                c_alive[nc] = alive[y, x]
                nc += 1
        # Insertion sort of candidate indices (at most grid_n^2 of them)
        for i in range(nc):
            perm[i] = i
        for i in range(1, nc):
            p = perm[i]
            j = i - 1
            while j >= 0:
                q = perm[j]
                if _cand_before(c_grow[p], abs(c_x[p] - mid), c_y[p], c_x[p],
                                c_grow[q], abs(c_x[q] - mid), c_y[q], c_x[q]):
                    perm[j + 1] = q
                    j -= 1
                else:
                    break
            perm[j + 1] = p
        for i in range(nc):
            p = perm[i]
            y = c_y[p]
            x = c_x[p]
            if c_alive[p]:
                new_state[y, x, 0] = c_u[p]
                new_state[y, x, 1] = c_v[p]
            elif c_grow[p] > 0.0 and alive_count < max_cells:
                new_alive[y, x] = True
                new_state[y, x, 0] = c_u[p]
                new_state[y, x, 1] = c_v[p]
                alive_count += 1
    return alive_h, state_h


def develop(genome: Genome, grid_n=GRID_N, steps=GROWTH_STEPS, bilateral=True, max_cells=MAX_CELLS):
    """Grow a 2D organism from 1 zygote cell using 15 genome floats."""
    alive_h, state_h = _grow_kernel(np.ascontiguousarray(genome.W, np.float32),
                                    np.ascontiguousarray(genome.b, np.float32),
                                    grid_n, steps, bool(bilateral), max_cells)
    history = [(alive_h[t], state_h[t]) for t in range(steps + 1)]
    alive, state = alive_h[-1], state_h[-1]
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    coords = np.argwhere(alive)
    id_map = np.full((grid_n, grid_n), -1, dtype=np.int32)
    id_map[coords[:, 0], coords[:, 1]] = np.arange(len(coords), dtype=np.int32)
    us = state[coords[:, 0], coords[:, 1], 0].tolist()
    vs = state[coords[:, 0], coords[:, 1], 1].tolist()
    cells = [dict(id=i, x=int(x), y=int(y), u=us[i], v=vs[i]) for i, (y, x) in enumerate(coords.tolist())]

    # Local neighbor wiring: w_ij = u_i * v_j (0 extra genome params)
    edges = []
    for cell in cells:
        i, x, y, ui = cell["id"], cell["x"], cell["y"], cell["u"]
        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < grid_n and 0 <= nx < grid_n:
                j = int(id_map[ny, nx])
                if j >= 0:
                    w = ui * vs[j]
                    if abs(w) > 0.05:
                        edges.append(dict(src=i, dst=j, weight=float(w)))

    return dict(history=history, cells=cells, edges=edges, grid_n=grid_n)


def _develop_reference(genome: Genome, grid_n=GRID_N, steps=GROWTH_STEPS, bilateral=True, max_cells=MAX_CELLS):
    """Plain-Python form of develop(), kept as the reference the compiled form must match."""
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
                # Explicit float64 accumulation in index order (BLAS order is not portable)
                out = np.array([sum(float(genome.W[k, j]) * float(inp[j]) for j in range(4)) + float(genome.b[k])
                                for k in range(3)], dtype=np.float32)
                grow = float(out[0])
                uv = np.array([math.tanh(float(o)) for o in out[1:]], dtype=np.float32)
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

    # Local neighbor wiring: w_ij = u_i * v_j (0 extra genome params)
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
