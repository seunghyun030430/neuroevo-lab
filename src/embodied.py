"""Embodied multi-agent 2D ecosystem driven by the 15-parameter developmental recipe.

Each organism grows its own 2D cell grid from Genome (15 floats). Every cell acts as:
  - Body mass & metabolic cost (more cells -> larger radius & storage, higher upkeep)
  - Boundary sensor (cells with < 4 neighbors sense food/walls along their outward normal,
    or all around when their exposed sides cancel out)
  - Nerve-net neuron (activity a_i ripples across adjacent weights w_ij = u_i * v_j)
  - Cilia actuator (cell activity at relative offset (rx_i, ry_i) creates thrust & torque)

Engine: per-tick organism state lives in world-owned slot arrays and one tick runs as a
numba-compiled kernel (_tick_kernel). Organism objects stay the public handle: their hot
fields are properties that read and write the world's arrays while the organism is alive in
a world, and plain storage otherwise (standalone or after death).
"""
import math

import numba as nb
import numpy as np

from .genome import Genome, develop, mutate_genome, random_genome

BODY_GRID = 9
BODY_STEPS = 6
# No cap below the grid itself: body size evolves through upkeep / thrust / reach trade-offs
# (docs/adr/body-size.md). --set BODY_MAX_CELLS=20 reproduces the earlier capped runs.
BODY_MAX_CELLS = BODY_GRID * BODY_GRID
CELL_SCALE = 0.28         # world units per body-grid cell

# World is 3x the original 64 per side; food and population counts scale with area (x9)
# so per-area densities match the 64-world runs.
WORLD_SIZE = 192.0
N_FOOD = 1350
FOOD_REGROW = 70
N_MAX = 432
N_MIN = 72
N_INIT = 216

MIN_AGE = 200
MAX_AGE = 1600
REPRO_TH = 0.85
REPRO_COST = 0.45
REPRO_CD = 140

SENSE_R = 9.0

# Food layout. FOOD_PATCHES = 0: uniform placement (default). K > 0: food (re)grows as a
# Gaussian cloud (sd FOOD_PATCH_SD) around K patch centres; each centre jumps to a random
# spot every FOOD_PATCH_LIFE ticks (staggered), so food sources move during a lifetime.
FOOD_PATCHES = 0
FOOD_PATCH_SD = 8.0
FOOD_PATCH_LIFE = 2000
SENSE_GAIN = 1.0          # food-signal multiplier; 0 cuts food sensing (ablation control)
# Boundary-sensor input (food signal and wall inhibition) drives the mirror-image cell across
# the body midline, so a stimulus on the left speeds the right-side cilia and turns the body
# toward it (Braitenberg vehicle 2b). 0 = same-side delivery, where food turns the body away.
SENSE_CROSS = 1
# Habitat split. 1: half the food grows uniformly over the left half of the world, the other
# half in FOOD_PATCHES moving patches whose centres stay in the right half (needs FOOD_PATCHES).
FOOD_SPLIT = 0
# Organism sensing. Boundary cells also sense other organisms within SENSE_R (as points at their
# centres, with the same alignment and distance falloff as food). Each neighbour counts with its
# relative size (n_other - n_self) / (n_other + n_self): + larger, - smaller. A cell scales the
# summed signal by its own developmental state u, so the sign of u decides approach or avoidance.
# SENSE_ORG_GAIN multiplies the signal; 0 = off.
SENSE_ORG_GAIN = 0.0
# Contact. 1: overlapping bodies (circles of the body radius) push apart after moving; the body
# with fewer cells moves more.
CONTACT = 0
# Predation. 1: an organism whose mouth is open (boundary activity > -0.1, the eating gate) and
# that touches one with at most 1 / PRED_RATIO of its cells kills it and gains
# PRED_GAIN_PER_CELL energy per prey cell. At most one kill per predator per tick.
PREDATION = 0
PRED_RATIO = 1.5
PRED_GAIN_PER_CELL = 0.01
# PREDATION = 2: size-structured kernel instead of the step rule (Loeuille & Loreau 2005). An open
# mouth touching another body kills it with probability
#   e_meat * exp(-(ln(n_prey / n_pred) - ln PRED_OPT)^2 / (2 PRED_WIDTH^2))   per tick and pair,
# so prey PRED_OPT times the predator's cell count are taken most readily, much smaller or larger
# ones rarely. e_meat comes from the diet trade-off below (1 without it).
# PRED_HANDLE: ticks after a kill during which the predator's mouth stays shut (no food, no
# kills; handling time). Applies to both predation rules. 0 = none.
PRED_OPT = 0.35
PRED_WIDTH = 0.4
PRED_HANDLE = 0
# Diet trade-off. Each genome carries a carnivory c in (0, 1) (src/genome.py Genome.diet). With
# DIET_Q > 0, food gives (1 - c)^DIET_Q of its energy and the predation kernel is scaled by
# e_meat = c^DIET_Q: DIET_Q > 1 makes generalists worse at both than the mean of two specialists
# (accelerating cost of breadth), DIET_Q = 1 is linear. DIET_Q = 0: no trade-off, c is neutral.
DIET_Q = 0.0
# Body hormone: GasNet-style gain modulation (Husbands et al. 1998) with no new genes. Each cell
# secretes max(0, v_i) * (a_i + 1) / 2 per tick into one well-mixed body level H, which decays by
# HORMONE_DECAY per tick. Cell i's net input is scaled by max(0, 1 + HORMONE_GAIN * u_i * H), so
# the sign of u decides whether the hormone excites or damps a cell. HORMONE_GAIN 0 = off.
# HORMONE_FIX >= 0 holds the modulating level at that value (H itself still evolves, as a control).
HORMONE_GAIN = 0.0
HORMONE_DECAY = 0.1
HORMONE_FIX = -1.0
# What drives secretion. 0: cell activity (above). 1 hunger, 2 meal: the same secretory cells
# release mean_i max(0, v_i) * S per tick, with the state input S = 1 - energy (hunger) or
# S = 1 / HORMONE_DECAY on a tick the organism ate, else 0 (meal; one meal raises H by as much as
# full starvation holds it at). HORMONE_STATE_FIX >= 0 holds S at that value (a control that keeps
# the mean secretion and each body's gland strength, and removes the state dynamics).
# World._yoke[slot] >= 0 (assays only) makes that organism use the state input of the organism in
# slot _yoke[slot] instead of its own (yoked control: same signal statistics, no link to its own
# state).
HORMONE_SRC = 0
HORMONE_STATE_FIX = -1.0

# Per-tick state that the kernel reads and writes. Stored in world slot arrays while an
# organism is alive in a world, in the organism itself otherwise.
# odo / turn: lifetime path length and summed |heading change|; n_children: births so far
# hstate: the latest own state input of a state-driven hormone (HORMONE_SRC 1, 2)
_FLOAT_FIELDS = ("x", "y", "hd", "energy", "hp", "odo", "turn", "hormone", "hstate")
_INT_FIELDS = ("age", "repro_cd", "eaten", "n_children", "handle")
_HOT_FIELDS = _FLOAT_FIELDS + _INT_FIELDS


def _hot_property(name):
    def get(self):
        w = self._w
        if w is None:
            return self._s[name]
        return w._buf[name][self._slot].item()

    def set_(self, value):
        w = self._w
        if w is None:
            self._s[name] = value
        else:
            w._buf[name][self._slot] = value

    return property(get, set_)


class Organism:
    """One developed organism. Body arrays are fixed at birth; hot fields live in the world."""

    def __init__(self, oid, genome: Genome, x, y, hd, gen=0, age=0, energy=0.65, hp=1.0,
                 repro_cd=80, eaten=0, rx=None, ry=None, nx=None, ny=None, is_boundary=None,
                 u=None, v=None, act=None, W_net=None, radius=0.5, mirror=None):
        z = np.zeros(0, np.float32)
        self._w = None
        self._slot = -1
        self._s = dict(x=float(x), y=float(y), hd=float(hd), energy=float(energy), hp=float(hp),
                       odo=0.0, turn=0.0, hormone=0.0, hstate=0.0, age=int(age),
                       repro_cd=int(repro_cd), eaten=int(eaten), n_children=0, handle=0)
        self.oid = oid
        self.genome = genome
        self.gen = gen
        self.rx = z if rx is None else rx
        self.ry = z if ry is None else ry
        self.nx = z if nx is None else nx
        self.ny = z if ny is None else ny
        self.is_boundary = np.zeros(0, np.bool_) if is_boundary is None else is_boundary
        self.u = z if u is None else u
        self.v = z if v is None else v
        self.W_net = np.zeros((0, 0), np.float32) if W_net is None else W_net
        self.radius = radius
        # mirror[i]: index of the cell mirrored across the midline (i itself when unpaired)
        self.mirror = np.arange(len(self.u), dtype=np.int64) if mirror is None else mirror
        self._act = np.zeros(len(self.u), np.float32) if act is None else act
        self.n_kills = 0
        self.cause = None   # set at death: "starvation", "old_age" or "predation"
        self.killer = None  # the organism that ate it (predation deaths)

    @property
    def act(self):
        w = self._w
        if w is None:
            return self._act
        return w._act[self._slot, :len(self.u)]

    @act.setter
    def act(self, value):
        w = self._w
        if w is None:
            self._act = np.asarray(value, np.float32)
        else:
            w._act[self._slot, :len(self.u)] = value


for _name in _HOT_FIELDS:
    setattr(Organism, _name, _hot_property(_name))


def build_organism(oid, genome: Genome, x, y, hd, gen=0, energy=0.65):
    """Develop a 15-param genome into a physical embodied organism."""
    grown = develop(genome, grid_n=BODY_GRID, steps=BODY_STEPS, bilateral=True, max_cells=BODY_MAX_CELLS)
    cells = grown["cells"]
    n = len(cells)
    coords = np.array([[c["x"], c["y"]] for c in cells], dtype=np.float32)
    cx, cy = coords[:, 0].mean(), coords[:, 1].mean()
    # Body frame: +y in grid = backward, -y = forward; x = left(-) / right(+)
    rx = (coords[:, 0] - cx) * CELL_SCALE
    ry = -(coords[:, 1] - cy) * CELL_SCALE  # forward is +ry in body frame

    # Boundary cells (any empty side) and their outward normal in body frame. Exposed sides
    # that cancel out (a lone cell, or the middle of a one-cell-wide line) leave a zero
    # normal: such a cell is still a boundary cell and senses in all directions.
    occ = {(c["x"], c["y"]) for c in cells}
    nx = np.zeros(n, np.float32)
    ny = np.zeros(n, np.float32)
    is_b = np.zeros(n, np.bool_)
    for i, c in enumerate(cells):
        gx, gy = c["x"], c["y"]
        ox, oy = 0.0, 0.0
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (gx + dx, gy + dy) not in occ:
                is_b[i] = True
                ox += dx
                oy -= dy  # invert y so forward is +y
        norm = math.hypot(ox, oy)
        if norm > 1e-6:
            nx[i] = ox / norm
            ny[i] = oy / norm

    mid = BODY_GRID // 2
    index = {(c["x"], c["y"]): i for i, c in enumerate(cells)}
    mirror = np.array([index.get((2 * mid - c["x"], c["y"]), i) for i, c in enumerate(cells)], np.int64)

    u = np.array([c["u"] for c in cells], dtype=np.float32)
    v = np.array([c["v"] for c in cells], dtype=np.float32)
    W_net = np.zeros((n, n), dtype=np.float32)
    for e in grown["edges"]:
        W_net[e["dst"], e["src"]] = e["weight"]

    dists = np.sqrt(rx * rx + ry * ry)
    radius = float(dists.max() + 0.5 * CELL_SCALE) if n > 0 else 0.4

    return Organism(
        oid=oid, genome=genome, x=float(x), y=float(y), hd=float(hd), gen=gen,
        energy=float(energy), rx=rx, ry=ry, nx=nx, ny=ny, is_boundary=is_b,
        u=u, v=v, act=np.zeros(n, np.float32), W_net=W_net, radius=radius, mirror=mirror,
    )


# ---------------------------------------------------------------------------------------
# Compiled tick kernel
# ---------------------------------------------------------------------------------------

@nb.njit(cache=True)
def _food_grid(fx, fy, falive, world_size, sense_r):
    """Bucket alive food into square cells no smaller than sense_r (ascending food index)."""
    g = max(1, int(world_size // sense_r))
    cs = world_size / g
    cell = np.full(len(fx), -1, np.int64)
    counts = np.zeros(g * g + 1, np.int64)
    for f in range(len(fx)):
        if falive[f]:
            cx = min(g - 1, max(0, int(fx[f] / cs)))
            cy = min(g - 1, max(0, int(fy[f] / cs)))
            cell[f] = cy * g + cx
            counts[cell[f] + 1] += 1
    start = np.cumsum(counts)
    fill = start[:-1].copy()
    idx = np.empty(start[-1], np.int64)
    for f in range(len(fx)):
        if cell[f] >= 0:
            idx[fill[cell[f]]] = f
            fill[cell[f]] += 1
    return g, cs, start, idx


@nb.njit(cache=True)
def _sense(order, X, Y, HD, NC, RX, RY, NX, NY, ISB, fx, fy, g, cs, start, idx, sense_r, width):
    """Boundary-cell food signals from tick-start positions: 1.4 * max over food within
    sense_r of max(0, align) * max(0, 1 - dist / sense_r); other cells get 0. align is the
    cosine to the outward normal, or 1 for a zero-normal boundary cell."""
    n_org = len(order)
    ext = np.zeros((n_org, width), np.float32)
    sig_max = np.zeros(width, np.float32)
    r2 = sense_r * sense_r
    sr = np.float32(sense_r)
    eps = np.float32(1e-4)
    for k in range(n_org):
        s = order[k]
        n = NC[s]
        ox = np.float32(X[s])
        oy = np.float32(Y[s])
        ch = np.float32(math.cos(HD[s]))
        sh = np.float32(math.sin(HD[s]))
        sig_max[:] = 0.0
        found = False
        gx = min(g - 1, max(0, int(X[s] / cs)))
        gy = min(g - 1, max(0, int(Y[s] / cs)))
        for cy in range(max(0, gy - 1), min(g, gy + 2)):
            for cx in range(max(0, gx - 1), min(g, gx + 2)):
                c = cy * g + cx
                for j in range(start[c], start[c + 1]):
                    f = idx[j]
                    dx = fx[f] - ox
                    dy = fy[f] - oy
                    if dx * dx + dy * dy < r2:
                        found = True
                        bf_y = dx * ch + dy * sh
                        bf_x = dx * sh - dy * ch
                        for i in range(n):
                            if ISB[s, i]:
                                vx = bf_x - RX[s, i]
                                vy = bf_y - RY[s, i]
                                dist = np.sqrt(vx * vx + vy * vy) + eps
                                if NX[s, i] == 0.0 and NY[s, i] == 0.0:
                                    align = np.float32(1.0)  # zero normal: all-around sensing
                                else:
                                    align = (vx * NX[s, i] + vy * NY[s, i]) / dist
                                sig = max(np.float32(0.0), align) * max(np.float32(0.0), np.float32(1.0) - dist / sr)
                                if sig > sig_max[i]:
                                    sig_max[i] = sig
        if found:
            for i in range(n):
                ext[k, i] = np.float32(np.float64(sig_max[i]) * 1.4)
    return ext


@nb.njit(cache=True)
def _sense_orgs(order, X, Y, HD, NC, RX, RY, NX, NY, ISB, U, world_size, sense_r, width):
    """Boundary-cell signals from other organisms at tick-start positions: for cell i, 1.4 * u_i *
    clip(sum over organisms within sense_r of rel * max(0, align) * max(0, 1 - dist / sense_r),
    -1, 1), where rel = (n_other - n_self) / (n_other + n_self) and align is as for food."""
    n_org = len(order)
    ox = np.empty(n_org, np.float32)
    oy = np.empty(n_org, np.float32)
    for k in range(n_org):
        ox[k] = X[order[k]]
        oy[k] = Y[order[k]]
    g, cs, start, idx = _food_grid(ox, oy, np.ones(n_org, np.bool_), world_size, sense_r)
    ext = np.zeros((n_org, width), np.float32)
    acc = np.zeros(width, np.float32)
    r2 = sense_r * sense_r
    sr = np.float32(sense_r)
    eps = np.float32(1e-4)
    for k in range(n_org):
        s = order[k]
        n = NC[s]
        ch = np.float32(math.cos(HD[s]))
        sh = np.float32(math.sin(HD[s]))
        acc[:] = 0.0
        gx = min(g - 1, max(0, int(ox[k] / cs)))
        gy = min(g - 1, max(0, int(oy[k] / cs)))
        for cy in range(max(0, gy - 1), min(g, gy + 2)):
            for cx in range(max(0, gx - 1), min(g, gx + 2)):
                c = cy * g + cx
                for jj in range(start[c], start[c + 1]):
                    j = idx[jj]
                    if j == k:
                        continue
                    dx = ox[j] - ox[k]
                    dy = oy[j] - oy[k]
                    if dx * dx + dy * dy < r2:
                        nj = NC[order[j]]
                        rel = np.float32((nj - n) / (nj + n))
                        if rel == 0.0:
                            continue
                        bf_y = dx * ch + dy * sh
                        bf_x = dx * sh - dy * ch
                        for i in range(n):
                            if ISB[s, i]:
                                vx = bf_x - RX[s, i]
                                vy = bf_y - RY[s, i]
                                dist = np.sqrt(vx * vx + vy * vy) + eps
                                if NX[s, i] == 0.0 and NY[s, i] == 0.0:
                                    align = np.float32(1.0)
                                else:
                                    align = (vx * NX[s, i] + vy * NY[s, i]) / dist
                                acc[i] += rel * max(np.float32(0.0), align) * max(np.float32(0.0), np.float32(1.0) - dist / sr)
        for i in range(n):
            if ISB[s, i]:
                ext[k, i] = np.float32(1.4) * U[s, i] * min(np.float32(1.0), max(np.float32(-1.0), acc[i]))
    return ext


@nb.njit(cache=True)
def _contact(order, X, Y, RAD, NC, EN, mouth, died, ready, killer, contact, predation, pred_ratio,
             gain_per_cell, world_size, pred_opt, pred_width, pred_handle, EMEAT, HANDLE, rand):
    """Body contact after moving, for living organisms in slot order. Predation first: in order,
    an organism with an open mouth kills the first touching organism with at most 1 / pred_ratio
    of its cells (predation 1) or, with predation 2, the first touching organism whose size-kernel
    kill probability exceeds the predator's draw rand[k] (killer[j] = k), and gains gain_per_cell
    energy per prey cell; its mouth then stays shut for pred_handle ticks. Then, if contact,
    each overlapping pair (circles of the body radius) is pushed apart once, the body with fewer
    cells moving more, and kept inside the world."""
    n_org = len(order)
    if n_org == 0 or (not contact and not predation):
        return
    ox = np.empty(n_org, np.float32)
    oy = np.empty(n_org, np.float32)
    r_max = 0.0
    for k in range(n_org):
        ox[k] = X[order[k]]
        oy[k] = Y[order[k]]
        r_max = max(r_max, RAD[order[k]])
    g, cs, start, idx = _food_grid(ox, oy, np.ones(n_org, np.bool_), world_size, max(2.0 * r_max, 1.0))
    if predation:
        for k in range(n_org):
            if died[k] or not mouth[k]:
                continue
            s = order[k]
            gx = min(g - 1, max(0, int(ox[k] / cs)))
            gy = min(g - 1, max(0, int(oy[k] / cs)))
            done = False
            for cy in range(max(0, gy - 1), min(g, gy + 2)):
                for cx in range(max(0, gx - 1), min(g, gx + 2)):
                    c = cy * g + cx
                    for jj in range(start[c], start[c + 1]):
                        j = idx[jj]
                        if done or j == k or died[j]:
                            continue
                        t = order[j]
                        if predation == 1:
                            if NC[s] < pred_ratio * NC[t]:
                                continue
                        else:
                            z = (math.log(NC[t] / NC[s]) - math.log(pred_opt)) / pred_width
                            if rand[k] >= EMEAT[s] * math.exp(-0.5 * z * z):
                                continue
                        dx = X[t] - X[s]
                        dy = Y[t] - Y[s]
                        rr = RAD[s] + RAD[t]
                        if dx * dx + dy * dy < rr * rr:
                            died[j] = True
                            ready[j] = False
                            killer[j] = k
                            EN[s] = min(1.0, EN[s] + gain_per_cell * NC[t])
                            HANDLE[s] = pred_handle
                            done = True
    if contact:
        for k in range(n_org):
            if died[k]:
                continue
            s = order[k]
            gx = min(g - 1, max(0, int(ox[k] / cs)))
            gy = min(g - 1, max(0, int(oy[k] / cs)))
            for cy in range(max(0, gy - 1), min(g, gy + 2)):
                for cx in range(max(0, gx - 1), min(g, gx + 2)):
                    c = cy * g + cx
                    for jj in range(start[c], start[c + 1]):
                        j = idx[jj]
                        if j <= k or died[j]:
                            continue
                        t = order[j]
                        dx = X[t] - X[s]
                        dy = Y[t] - Y[s]
                        d = math.sqrt(dx * dx + dy * dy)
                        overlap = RAD[s] + RAD[t] - d
                        if overlap <= 0.0:
                            continue
                        if d < 1e-9:
                            ux, uy = 1.0, 0.0
                        else:
                            ux, uy = dx / d, dy / d
                        share_s = NC[t] / (NC[s] + NC[t])   # fewer cells -> larger share
                        ms = RAD[s] + 0.5
                        mt = RAD[t] + 0.5
                        X[s] = min(max(X[s] - ux * overlap * share_s, ms), world_size - ms)
                        Y[s] = min(max(Y[s] - uy * overlap * share_s, ms), world_size - ms)
                        X[t] = min(max(X[t] + ux * overlap * (1.0 - share_s), mt), world_size - mt)
                        Y[t] = min(max(Y[t] + uy * overlap * (1.0 - share_s), mt), world_size - mt)


@nb.njit(cache=True)
def _tick_kernel(order, X, Y, HD, EN, HP, ODO, TURN, AGE, CD, EATEN, ACT, W, RX, RY, NX, NY, ISB,
                 MIR, sense_cross, NC, RAD, fx, fy, falive, ftimer, world_size, sense_r, sense_gain, food_regrow,
                 min_age, max_age, repro_th, died, ready, U, sense_org_gain, mouth,
                 V, HOR, hormone_gain, hormone_decay, hormone_fix, hormone_src, hormone_state_fix,
                 YOKE, HST, EPLANT, HANDLE):
    """One tick of sensing, nerve net, propulsion, metabolism, eating, health and
    death checks, for organisms in slot order `order` (eating contention follows that order).
    Sets died[k] / ready[k] (alive and able to reproduce) and mouth[k] (eating gate open) per
    position k. Organism signals (sense_org_gain != 0) add to food signals before the wall cue."""
    width = ACT.shape[1]
    g, cs, start, idx = _food_grid(fx, fy, falive, world_size, sense_r)
    ext_all = _sense(order, X, Y, HD, NC, RX, RY, NX, NY, ISB, fx, fy, g, cs, start, idx,
                     sense_r, width)
    if sense_gain != 1.0:
        ext_all *= np.float32(sense_gain)
    if sense_org_gain != 0.0:
        ext_all += np.float32(sense_org_gain) * _sense_orgs(order, X, Y, HD, NC, RX, RY, NX, NY, ISB, U,
                                                            world_size, sense_r, width)
    new_act = np.zeros(width, np.float32)
    crossed = np.zeros(width, np.float32)
    for k in range(len(order)):
        s = order[k]
        n = NC[s]
        ext = ext_all[k]

        # 1. Wall proximity inhibition on boundary cells, delivered with the food signal to the
        #    mirror cell when sense_cross; weak hunger cue to all cells
        x = X[s]
        y = Y[s]
        wall_d = min(x, world_size - x, y, world_size - y)
        if wall_d < 4.0:
            wall = np.float32((1.0 - wall_d / 4.0) * 0.6)
            for i in range(n):
                if ISB[s, i]:
                    ext[i] -= wall
        if sense_cross:
            for i in range(n):
                crossed[i] = ext[MIR[s, i]]
            for i in range(n):
                ext[i] = crossed[i]
        hunger = np.float32((0.5 - EN[s]) * 0.25)
        for i in range(n):
            ext[i] += hunger

        # 2. Nerve-net wave propagation: a(t+1) = tanh(W_net @ a(t) + ext)
        for i in range(n):
            acc = np.float32(0.0)
            for j in range(n):
                acc += W[s, i, j] * ACT[s, j]
            if hormone_gain != 0.0:
                h = HOR[s] if hormone_fix < 0.0 else hormone_fix
                gain_i = max(0.0, 1.0 + hormone_gain * U[s, i] * h)
                new_act[i] = np.tanh(np.float32(gain_i) * (acc + ext[i]))
            else:
                new_act[i] = np.tanh(acc + ext[i])
        if hormone_gain != 0.0 and hormone_src == 0:
            sec = 0.0
            for i in range(n):
                sec += max(0.0, V[s, i]) * 0.5 * (new_act[i] + 1.0)
            HOR[s] = (1.0 - hormone_decay) * HOR[s] + sec / max(n, 1)
        # 3. Cilia propulsion & torque from cell geometry
        fsum = np.float32(0.0)
        tsum = np.float32(0.0)
        bmax = np.float32(-np.inf)
        has_b = False
        for i in range(n):
            ACT[s, i] = new_act[i]
            force = np.float32(0.5) * (new_act[i] + np.float32(1.0))
            fsum += force
            tsum += RX[s, i] * force
            if ISB[s, i]:
                has_b = True
                if new_act[i] > bmax:
                    bmax = new_act[i]
        mass = max(float(n), 1.0)
        thrust = float(fsum) / (mass ** 0.78) * 0.18
        torque = float(tsum) / (mass ** 0.9) * 0.55
        torque = max(-0.3, min(0.3, torque))
        hd = (HD[s] + torque + math.pi) % (2.0 * math.pi) - math.pi
        HD[s] = hd
        TURN[s] += abs(torque)
        margin = RAD[s] + 0.5
        x0 = x
        y0 = y
        x = min(max(x + math.cos(hd) * thrust, margin), world_size - margin)
        y = min(max(y + math.sin(hd) * thrust, margin), world_size - margin)
        X[s] = x
        Y[s] = y
        ODO[s] += math.hypot(x - x0, y - y0)

        # 4. Metabolism (scales with cell count and speed)
        cost = 0.0007 + 0.00009 * n + 0.0012 * thrust * thrust
        energy = EN[s] - cost

        # 5. Eating on contact (lowest-index food still uneaten) if boundary activity > -0.1
        mouth[k] = (not has_b) or bmax > -0.1
        if HANDLE[s] > 0:               # handling a kill: mouth shut
            HANDLE[s] -= 1
            mouth[k] = False
        ate = False
        if mouth[k]:
            eat_r2 = (RAD[s] + 0.65) ** 2
            x32 = np.float32(x)
            y32 = np.float32(y)
            best = -1
            gx = min(g - 1, max(0, int(x / cs)))
            gy = min(g - 1, max(0, int(y / cs)))
            for cy in range(max(0, gy - 1), min(g, gy + 2)):
                for cx in range(max(0, gx - 1), min(g, gx + 2)):
                    c = cy * g + cx
                    for j in range(start[c], start[c + 1]):
                        f = idx[j]
                        if falive[f] and (best < 0 or f < best):
                            dx = fx[f] - x32
                            dy = fy[f] - y32
                            if dx * dx + dy * dy < eat_r2:
                                best = f
            if best >= 0:
                falive[best] = False
                ftimer[best] = food_regrow
                energy = min(1.0, energy + 0.22 * EPLANT[s])
                EATEN[s] += 1
                ate = True

        # 5b. State-driven hormone secretion (hunger or meal), from the same secretory cells
        if hormone_gain != 0.0 and hormone_src != 0:
            if hormone_src == 1:
                own = 1.0 - min(1.0, max(0.0, energy))
            else:
                own = 1.0 / hormone_decay if ate else 0.0
            HST[s] = own
            if hormone_state_fix >= 0.0:
                state = hormone_state_fix
            elif YOKE[s] >= 0:
                state = HST[YOKE[s]]
            else:
                state = own
            gland = 0.0
            for i in range(n):
                gland += max(0.0, V[s, i])
            HOR[s] = (1.0 - hormone_decay) * HOR[s] + gland / max(n, 1) * state

        # 6. Health, aging, death
        hp = HP[s]
        if energy <= 0.0:
            energy = 0.0
            hp -= 0.012
        elif energy > 0.35:
            hp = min(1.0, hp + 0.001)
        EN[s] = energy
        HP[s] = hp
        AGE[s] += 1
        if CD[s] > 0:
            CD[s] -= 1
        dead = hp <= 0.0 or AGE[s] >= max_age
        died[k] = dead
        ready[k] = (not dead) and AGE[s] >= min_age and energy >= repro_th and CD[s] <= 0


class EmbodiedWorld:
    """Shared 2D world where developed organisms sense, swim, eat, die, and reproduce.

    Each tick: sensing reads tick-start positions and food; then organisms act in list order
    (eating contention follows it); dead organisms are removed; then organisms able to
    reproduce give birth in list order while the population is below N_MAX.
    """

    def __init__(self, seed=0, n_init=N_INIT):
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.next_oid = 0
        self.total_births = 0
        self.total_deaths = 0

        k = FOOD_PATCHES
        if FOOD_SPLIT and k == 0:
            raise ValueError("FOOD_SPLIT needs FOOD_PATCHES > 0")
        self.px = self.rng.uniform(*self._patch_x_range(), k)
        self.py = self.rng.uniform(20.0, WORLD_SIZE - 20.0, k)
        self.ptimer = self.rng.integers(1, FOOD_PATCH_LIFE + 1, k)
        self.fx, self.fy = self._place_food(np.arange(N_FOOD))
        self.total_kills = 0
        self.falive = np.ones(N_FOOD, dtype=np.bool_)
        self.ftimer = np.zeros(N_FOOD, dtype=np.int32)

        self._width = BODY_MAX_CELLS
        self._alloc(max(N_MAX, n_init) + N_MIN)

        self.orgs: list[Organism] = []
        self.last_deaths: list[Organism] = []   # removed during the latest tick
        self.last_births: list[Organism] = []   # born during the latest tick (not abiogenesis)
        for _ in range(n_init):
            self._spawn_random()

    # ---- slot storage --------------------------------------------------------------------

    def _alloc(self, cap):
        w = self._width
        self._cap = cap
        self._buf = {k: np.zeros(cap, np.float64) for k in _FLOAT_FIELDS}
        self._buf.update({k: np.zeros(cap, np.int64) for k in _INT_FIELDS})
        self._act = np.zeros((cap, w), np.float32)
        self._W = np.zeros((cap, w, w), np.float32)
        self._rx = np.zeros((cap, w), np.float32)
        self._ry = np.zeros((cap, w), np.float32)
        self._nx = np.zeros((cap, w), np.float32)
        self._ny = np.zeros((cap, w), np.float32)
        self._isb = np.zeros((cap, w), np.bool_)
        self._mir = np.zeros((cap, w), np.int64)
        self._u = np.zeros((cap, w), np.float32)
        self._v = np.zeros((cap, w), np.float32)
        self._nc = np.zeros(cap, np.int64)
        self._rad = np.zeros(cap, np.float64)
        self._yoke = np.full(cap, -1, np.int64)
        self._diet = np.zeros(cap, np.float64)   # carnivory c of the genome
        self._owner = [None] * cap
        self._free = list(range(cap - 1, -1, -1))

    def _grow(self, cap):
        owners = [o for o in self._owner if o is not None]
        for o in owners:
            self._unbind(o)
        self._alloc(cap)
        for o in owners:
            self._bind(o)

    def _bind(self, org):
        n = len(org.u)
        if n > self._width:
            raise ValueError(f"organism has {n} cells, more than BODY_MAX_CELLS={self._width}")
        if not self._free:
            self._grow(2 * self._cap)
        slot = self._free.pop()
        for k in _HOT_FIELDS:
            self._buf[k][slot] = org._s[k]
        self._act[slot] = 0.0
        self._act[slot, :n] = org._act
        self._W[slot] = 0.0
        self._W[slot, :n, :n] = org.W_net
        for arr, src in ((self._rx, org.rx), (self._ry, org.ry), (self._nx, org.nx), (self._ny, org.ny)):
            arr[slot] = 0.0
            arr[slot, :n] = src
        self._isb[slot] = False
        self._isb[slot, :n] = org.is_boundary
        self._mir[slot] = 0
        self._mir[slot, :n] = org.mirror
        self._u[slot] = 0.0
        self._u[slot, :n] = org.u
        self._v[slot] = 0.0
        self._v[slot, :n] = org.v
        self._nc[slot] = n
        self._rad[slot] = org.radius
        self._diet[slot] = 1.0 / (1.0 + math.exp(-org.genome.diet))
        self._owner[slot] = org
        org._w, org._slot = self, slot

    def _unbind(self, org):
        slot = org._slot
        org._s = {k: self._buf[k][slot].item() for k in _HOT_FIELDS}
        org._act = self._act[slot, :len(org.u)].copy()
        org._w, org._slot = None, -1
        self._owner[slot] = None
        self._free.append(slot)

    def _sync(self):
        """Bind organisms added to self.orgs from outside; release ones removed from it."""
        orgs = self.orgs
        unbound = [o for o in orgs if o._w is not self]
        if len(orgs) - len(unbound) != self._cap - len(self._free):
            listed = {id(o) for o in orgs}
            for o in list(self._owner):
                if o is not None and id(o) not in listed:
                    self._unbind(o)
        for o in unbound:
            if o._w is not None:
                o._w._unbind(o)
            self._bind(o)

    def _spawn_random(self):
        genome = random_genome(int(self.rng.integers(0, 2**31 - 1)))
        org = build_organism(
            self.next_oid, genome,
            x=self.rng.uniform(4.0, WORLD_SIZE - 4.0),
            y=self.rng.uniform(4.0, WORLD_SIZE - 4.0),
            hd=self.rng.uniform(-math.pi, math.pi),
            gen=0, energy=0.65,
        )
        self.next_oid += 1
        self.orgs.append(org)

    @staticmethod
    def _patch_x_range():
        """x range for patch centres: the right half under FOOD_SPLIT, else the whole world."""
        return (WORLD_SIZE / 2.0 + 20.0 if FOOD_SPLIT else 20.0), WORLD_SIZE - 20.0

    def _place_food(self, idx):
        """Positions for the food items idx (re)growing now: uniform, around random patch
        centres, or, under FOOD_SPLIT, uniform in the left half for the first N_FOOD // 2 items
        and patchy in the right half for the rest."""
        n = len(idx)
        lo, hi = 3.0, WORLD_SIZE - 3.0
        if FOOD_SPLIT:
            half = WORLD_SIZE / 2.0
            uni = idx < N_FOOD // 2
            m = int(uni.sum())
            fx = np.empty(n, np.float32)
            fy = np.empty(n, np.float32)
            fx[uni] = self.rng.uniform(lo, half, m)
            fy[uni] = self.rng.uniform(lo, hi, m)
            p = self.rng.integers(0, FOOD_PATCHES, n - m)
            fx[~uni] = np.clip(self.px[p] + self.rng.normal(0.0, FOOD_PATCH_SD, n - m), half, hi)
            fy[~uni] = np.clip(self.py[p] + self.rng.normal(0.0, FOOD_PATCH_SD, n - m), lo, hi)
            return fx, fy
        if FOOD_PATCHES == 0:
            fx = self.rng.uniform(lo, hi, n).astype(np.float32)
            fy = self.rng.uniform(lo, hi, n).astype(np.float32)
            return fx, fy
        p = self.rng.integers(0, FOOD_PATCHES, n)
        fx = self.px[p] + self.rng.normal(0.0, FOOD_PATCH_SD, n)
        fy = self.py[p] + self.rng.normal(0.0, FOOD_PATCH_SD, n)
        return np.clip(fx, lo, hi).astype(np.float32), np.clip(fy, lo, hi).astype(np.float32)

    def _food_snapshot(self):
        g, cs, start, idx = _food_grid(self.fx, self.fy, self.falive, WORLD_SIZE, SENSE_R)
        return g, cs, start, idx

    def sense_food(self):
        """Tick-start food signals of self.orgs: row k, first len(org.u) entries."""
        self._sync()
        order = np.array([o._slot for o in self.orgs], np.int64)
        g, cs, start, idx = self._food_snapshot()
        return _sense(order, self._buf["x"], self._buf["y"], self._buf["hd"], self._nc, self._rx,
                      self._ry, self._nx, self._ny, self._isb, self.fx, self.fy, g, cs, start, idx,
                      SENSE_R, self._width)

    def sense_orgs(self):
        """Tick-start organism signals of self.orgs before SENSE_ORG_GAIN: row k, first len(org.u)
        entries."""
        self._sync()
        order = np.array([o._slot for o in self.orgs], np.int64)
        return _sense_orgs(order, self._buf["x"], self._buf["y"], self._buf["hd"], self._nc, self._rx,
                           self._ry, self._nx, self._ny, self._isb, self._u, WORLD_SIZE, SENSE_R, self._width)

    # ---- tick --------------------------------------------------------------------------------

    def step(self):
        self.tick += 1
        self._sync()
        orgs = self.orgs
        n_org = len(orgs)
        order = np.array([o._slot for o in orgs], np.int64)
        died = np.zeros(n_org, np.bool_)
        ready = np.zeros(n_org, np.bool_)
        mouth = np.zeros(n_org, np.bool_)
        killer = np.full(n_org, -1, np.int64)
        b = self._buf
        if DIET_Q > 0.0:
            eplant = (1.0 - self._diet) ** DIET_Q
            emeat = self._diet ** DIET_Q
        else:
            eplant = emeat = np.ones(self._cap)
        # one draw per organism and tick for the predation kernel (none otherwise, so the world's
        # random stream is unchanged without it)
        rand = self.rng.random(n_org) if PREDATION == 2 else np.zeros(n_org)
        _tick_kernel(order, b["x"], b["y"], b["hd"], b["energy"], b["hp"], b["odo"],
                     b["turn"], b["age"],
                     b["repro_cd"], b["eaten"], self._act, self._W, self._rx, self._ry, self._nx,
                     self._ny, self._isb, self._mir, SENSE_CROSS, self._nc, self._rad, self.fx, self.fy,
                     self.falive, self.ftimer, WORLD_SIZE, SENSE_R, SENSE_GAIN, FOOD_REGROW, MIN_AGE,
                     MAX_AGE, REPRO_TH, died, ready, self._u, SENSE_ORG_GAIN, mouth,
                     self._v, b["hormone"], HORMONE_GAIN, HORMONE_DECAY, HORMONE_FIX,
                     HORMONE_SRC, HORMONE_STATE_FIX, self._yoke, b["hstate"], eplant, b["handle"])
        _contact(order, b["x"], b["y"], self._rad, self._nc, b["energy"], mouth, died, ready, killer,
                 CONTACT, PREDATION, PRED_RATIO, PRED_GAIN_PER_CELL, WORLD_SIZE, PRED_OPT, PRED_WIDTH,
                 PRED_HANDLE, emeat, b["handle"], rand)

        survivors = []
        self.last_deaths = []
        for k, org in enumerate(orgs):
            if died[k]:
                if killer[k] >= 0:
                    org.cause = "predation"
                    org.killer = orgs[killer[k]]
                    orgs[killer[k]].n_kills += 1
                    self.total_kills += 1
                else:
                    org.cause = "starvation" if org.hp <= 0.0 else "old_age"
                self._unbind(org)
                self.total_deaths += 1
                self.last_deaths.append(org)
            else:
                survivors.append(org)

        # Period-based endogenous reproduction with genome mutation, in list order under the cap
        pop = len(survivors)
        newborns = []
        for k in np.flatnonzero(ready):
            if pop >= N_MAX:
                break
            org = orgs[k]
            child_genome = mutate_genome(org.genome, seed=int(self.rng.integers(0, 2**31 - 1)))
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            cx = min(max(org.x + math.cos(ang) * (org.radius * 2.2), 2.0), WORLD_SIZE - 2.0)
            cy = min(max(org.y + math.sin(ang) * (org.radius * 2.2), 2.0), WORLD_SIZE - 2.0)
            child = build_organism(
                self.next_oid, child_genome, cx, cy,
                hd=float(self.rng.uniform(-math.pi, math.pi)),
                gen=org.gen + 1, energy=REPRO_COST,
            )
            self.next_oid += 1
            org.energy -= REPRO_COST
            org.repro_cd = REPRO_CD
            org.n_children += 1
            self.total_births += 1
            pop += 1
            newborns.append(child)

        self.orgs = survivors + newborns
        self.last_births = newborns

        # Gentle abiogenesis guard so sandbox never stays permanently empty
        while len(self.orgs) < N_MIN:
            self._spawn_random()

        # Patch relocation, then food regrowth
        if FOOD_PATCHES:
            self.ptimer -= 1
            moved = np.flatnonzero(self.ptimer <= 0)
            if len(moved):
                self.px[moved] = self.rng.uniform(*self._patch_x_range(), len(moved))
                self.py[moved] = self.rng.uniform(20.0, WORLD_SIZE - 20.0, len(moved))
                self.ptimer[moved] = FOOD_PATCH_LIFE
        dead_f = np.flatnonzero(~self.falive)
        if len(dead_f) > 0:
            self.ftimer[dead_f] -= 1
            respawn = dead_f[self.ftimer[dead_f] <= 0]
            if len(respawn) > 0:
                self.fx[respawn], self.fy[respawn] = self._place_food(respawn)
                self.falive[respawn] = True
