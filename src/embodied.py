"""Embodied multi-agent 2D ecosystem driven by the 15-parameter developmental recipe.

Each organism grows its own 2D cell grid from DevDNA (15 floats). Every cell acts as:
  - Body mass & metabolic cost (more cells -> larger radius & storage, higher upkeep)
  - Boundary sensor (cells with < 4 neighbors sense food/walls along their outward normal)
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

from .dev import DevDNA, develop, mutate_dna, random_dna

BODY_GRID = 9
BODY_STEPS = 6
BODY_MAX_CELLS = 20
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

# Aging modes (EmbodiedWorld(aging=...)):
#   "cutoff": hard death at MAX_AGE (original rule)
#   "damage": no age limit; death emerges from accumulated damage D in [0, 1]
#   "none":   no age limit and no damage (control)
AGING_MODES = ("cutoff", "damage", "none")
# Damage mode. Per tick: D += DMG_BASE + DMG_ACT * thrust^2 - r * D * (1 - D).
# Repair slows as damage grows (D * (1 - D)), so input above r / 4 runs away to D = 1
# while lower input settles at a stable equilibrium (no aging).
DMG_BASE = 0.0002
DMG_ACT = 0.012
REPAIR_MAX = 0.008        # r = REPAIR_MAX * sigmoid(dna.lh[0])
REPAIR_COST = 0.1         # energy per tick = REPAIR_COST * r
DMG_COST = 1.0            # upkeep multiplier: (1 + DMG_COST * D)
DMG_THRUST = 0.5          # thrust multiplier: (1 - DMG_THRUST * D)
DMG_HAZARD = 0.02         # per-tick death probability = DMG_HAZARD * D^DMG_HAZARD_EXP
DMG_HAZARD_EXP = 3.0

SENSE_R = 9.0
AGING_CODE = {"cutoff": 0, "damage": 1, "none": 2}

# Per-tick state that the kernel reads and writes. Stored in world slot arrays while an
# organism is alive in a world, in the organism itself otherwise.
# odo / turn: lifetime path length and summed |heading change|; n_children: births so far
_FLOAT_FIELDS = ("x", "y", "hd", "energy", "hp", "damage", "odo", "turn")
_INT_FIELDS = ("age", "repro_cd", "eaten", "n_children")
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

    def __init__(self, oid, dna: DevDNA, x, y, hd, gen=0, age=0, energy=0.65, hp=1.0,
                 repro_cd=80, eaten=0, rx=None, ry=None, nx=None, ny=None, is_boundary=None,
                 u=None, v=None, act=None, W_net=None, radius=0.5, damage=0.0):
        z = np.zeros(0, np.float32)
        self._w = None
        self._slot = -1
        self._s = dict(x=float(x), y=float(y), hd=float(hd), energy=float(energy), hp=float(hp),
                       damage=float(damage), odo=0.0, turn=0.0, age=int(age),
                       repro_cd=int(repro_cd), eaten=int(eaten), n_children=0)
        self.oid = oid
        self.dna = dna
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
        self._act = np.zeros(len(self.u), np.float32) if act is None else act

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


def build_organism(oid, dna: DevDNA, x, y, hd, gen=0, energy=0.65):
    """Develop a 15-param DNA into a physical embodied organism."""
    dev = develop(dna, grid_n=BODY_GRID, steps=BODY_STEPS, bilateral=True, max_cells=BODY_MAX_CELLS)
    cells = dev["cells"]
    n = len(cells)
    coords = np.array([[c["x"], c["y"]] for c in cells], dtype=np.float32)
    cx, cy = coords[:, 0].mean(), coords[:, 1].mean()
    # Body frame: +y in grid = backward, -y = forward; x = left(-) / right(+)
    rx = (coords[:, 0] - cx) * CELL_SCALE
    ry = -(coords[:, 1] - cy) * CELL_SCALE  # forward is +ry in body frame

    # Detect boundary cells and their outward normal in body frame
    occ = {(c["x"], c["y"]) for c in cells}
    nx = np.zeros(n, np.float32)
    ny = np.zeros(n, np.float32)
    is_b = np.zeros(n, np.bool_)
    for i, c in enumerate(cells):
        gx, gy = c["x"], c["y"]
        ox, oy = 0.0, 0.0
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (gx + dx, gy + dy) not in occ:
                ox += dx
                oy -= dy  # invert y so forward is +y
        norm = math.hypot(ox, oy)
        if norm > 1e-6:
            is_b[i] = True
            nx[i] = ox / norm
            ny[i] = oy / norm

    u = np.array([c["u"] for c in cells], dtype=np.float32)
    v = np.array([c["v"] for c in cells], dtype=np.float32)
    W_net = np.zeros((n, n), dtype=np.float32)
    for e in dev["edges"]:
        W_net[e["dst"], e["src"]] = e["weight"]

    dists = np.sqrt(rx * rx + ry * ry)
    radius = float(dists.max() + 0.5 * CELL_SCALE) if n > 0 else 0.4

    return Organism(
        oid=oid, dna=dna, x=float(x), y=float(y), hd=float(hd), gen=gen,
        energy=float(energy), rx=rx, ry=ry, nx=nx, ny=ny, is_boundary=is_b,
        u=u, v=v, act=np.zeros(n, np.float32), W_net=W_net, radius=radius,
    )


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-float(x)))


def repair_rate(dna: DevDNA):
    """Per-tick repair capacity r in (0, REPAIR_MAX), from life-history gene lh[0]."""
    return REPAIR_MAX * _sigmoid(dna.lh[0])


def damage_share(dna: DevDNA):
    """Fraction q in (0, 1) of the parent's damage moved to its offspring at birth (lh[1])."""
    return _sigmoid(dna.lh[1])


def damage_step(d, thrust, r, scale=1.0):
    """One tick of damage: activity-driven input (times scale) minus repair that weakens as damage grows."""
    return min(1.0, max(0.0, d + scale * (DMG_BASE + DMG_ACT * thrust * thrust) - r * d * (1.0 - d)))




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
    sense_r of max(0, align) * max(0, 1 - dist / sense_r); other cells get 0."""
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
                                align = (vx * NX[s, i] + vy * NY[s, i]) / dist
                                sig = max(np.float32(0.0), align) * max(np.float32(0.0), np.float32(1.0) - dist / sr)
                                if sig > sig_max[i]:
                                    sig_max[i] = sig
        if found:
            for i in range(n):
                ext[k, i] = np.float32(np.float64(sig_max[i]) * 1.4)
    return ext


@nb.njit(cache=True)
def _tick_kernel(order, X, Y, HD, EN, HP, DMG, ODO, TURN, AGE, CD, EATEN, ACT, W, RX, RY, NX, NY, ISB,
                 NC, RAD, RREP, fx, fy, falive, ftimer, u_death, aging, dmg_scale, world_size,
                 sense_r, food_regrow, min_age, max_age, repro_th, dmg_base, dmg_act,
                 repair_cost, dmg_cost, dmg_thrust, dmg_hazard, dmg_hazard_exp, died, ready):
    """One tick of sensing, nerve net, propulsion, metabolism, damage, eating, health and
    death checks, for organisms in slot order `order` (eating contention follows that order).
    Sets died[k] / ready[k] (alive and able to reproduce) per position k."""
    width = ACT.shape[1]
    g, cs, start, idx = _food_grid(fx, fy, falive, world_size, sense_r)
    ext_all = _sense(order, X, Y, HD, NC, RX, RY, NX, NY, ISB, fx, fy, g, cs, start, idx,
                     sense_r, width)
    new_act = np.zeros(width, np.float32)
    for k in range(len(order)):
        s = order[k]
        n = NC[s]
        ext = ext_all[k]

        # 1. Wall proximity inhibition on boundary cells, weak hunger cue to all cells
        x = X[s]
        y = Y[s]
        wall_d = min(x, world_size - x, y, world_size - y)
        if wall_d < 4.0:
            wall = np.float32((1.0 - wall_d / 4.0) * 0.6)
            for i in range(n):
                if ISB[s, i]:
                    ext[i] -= wall
        hunger = np.float32((0.5 - EN[s]) * 0.25)
        for i in range(n):
            ext[i] += hunger

        # 2. Nerve-net wave propagation: a(t+1) = tanh(W_net @ a(t) + ext)
        for i in range(n):
            acc = np.float32(0.0)
            for j in range(n):
                acc += W[s, i, j] * ACT[s, j]
            new_act[i] = np.tanh(acc + ext[i])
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
        if aging == 1:
            thrust *= 1.0 - dmg_thrust * DMG[s]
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

        # 4. Metabolism (scales with cell count), damage cost, repair cost and damage update
        cost = 0.0007 + 0.00009 * n + 0.0012 * thrust * thrust
        if aging == 1:
            d = DMG[s]
            r = RREP[s]
            cost = cost * (1.0 + dmg_cost * d) + repair_cost * r
            DMG[s] = min(1.0, max(0.0, d + dmg_scale * (dmg_base + dmg_act * thrust * thrust)
                                  - r * d * (1.0 - d)))
        energy = EN[s] - cost

        # 5. Eating on contact (lowest-index food still uneaten) if boundary activity > -0.1
        if not has_b or bmax > -0.1:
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
                energy = min(1.0, energy + 0.22)
                EATEN[s] += 1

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
        dead = hp <= 0.0
        if aging == 1:
            dead = dead or u_death[k] < dmg_hazard * DMG[s] ** dmg_hazard_exp
        elif aging == 0:
            dead = dead or AGE[s] >= max_age
        died[k] = dead
        ready[k] = (not dead) and AGE[s] >= min_age and energy >= repro_th and CD[s] <= 0


class EmbodiedWorld:
    """Shared 2D world where developed organisms sense, swim, eat, die, and reproduce.

    Each tick: sensing reads tick-start positions and food; then organisms act in list order
    (eating contention follows it); dead organisms are removed; then organisms able to
    reproduce give birth in list order while the population is below N_MAX.
    """

    def __init__(self, seed=0, n_init=N_INIT, aging="cutoff", dmg_scale=1.0, lh_inert=False,
                 lh_frozen=False, lh_shuffle=0):
        """aging: see AGING_MODES. Damage mode only: dmg_scale multiplies damage input
        (stress level); lh_inert pins repair and damage share to their midpoints while the
        life-history genes still mutate, as a drift control for those genes. lh_frozen
        copies life-history genes unmutated to children (competition assays). lh_shuffle > 0
        randomly permutes life-history genes among all living organisms every lh_shuffle
        ticks (own RNG), which breaks their linkage to body lineages while each gene copy
        still spreads only through its carriers' births."""
        if aging not in AGING_MODES:
            raise ValueError(f"aging must be one of {AGING_MODES}, got {aging!r}")
        self.aging = aging
        self.dmg_scale = float(dmg_scale)
        self.lh_inert = bool(lh_inert)
        self.lh_frozen = bool(lh_frozen)
        self.lh_shuffle = int(lh_shuffle)
        self.lh_rng = np.random.default_rng([seed, 7])
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.next_oid = 0
        self.total_births = 0
        self.total_deaths = 0

        self.fx = self.rng.uniform(3.0, WORLD_SIZE - 3.0, N_FOOD).astype(np.float32)
        self.fy = self.rng.uniform(3.0, WORLD_SIZE - 3.0, N_FOOD).astype(np.float32)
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
        self._nc = np.zeros(cap, np.int64)
        self._rad = np.zeros(cap, np.float64)
        self._rrep = np.zeros(cap, np.float64)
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
        self._nc[slot] = n
        self._rad[slot] = org.radius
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
        dna = random_dna(int(self.rng.integers(0, 2**31 - 1)))
        org = build_organism(
            self.next_oid, dna,
            x=self.rng.uniform(4.0, WORLD_SIZE - 4.0),
            y=self.rng.uniform(4.0, WORLD_SIZE - 4.0),
            hd=self.rng.uniform(-math.pi, math.pi),
            gen=0, energy=0.65,
        )
        self.next_oid += 1
        self.orgs.append(org)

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

    # ---- tick --------------------------------------------------------------------------------

    def step(self):
        self.tick += 1
        self._sync()
        orgs = self.orgs
        n_org = len(orgs)
        order = np.array([o._slot for o in orgs], np.int64)
        aging = AGING_CODE[self.aging]
        if aging == 1:
            if self.lh_inert:
                self._rrep[order] = REPAIR_MAX * 0.5
            elif n_org:
                lh0 = np.array([o.dna.lh[0] for o in orgs], np.float64)
                self._rrep[order] = REPAIR_MAX / (1.0 + np.exp(-lh0))
            u_death = self.rng.random(n_org)
        else:
            u_death = np.zeros(n_org)
        died = np.zeros(n_org, np.bool_)
        ready = np.zeros(n_org, np.bool_)
        b = self._buf
        _tick_kernel(order, b["x"], b["y"], b["hd"], b["energy"], b["hp"], b["damage"], b["odo"],
                     b["turn"], b["age"],
                     b["repro_cd"], b["eaten"], self._act, self._W, self._rx, self._ry, self._nx,
                     self._ny, self._isb, self._nc, self._rad, self._rrep, self.fx, self.fy,
                     self.falive, self.ftimer, u_death, aging, self.dmg_scale, WORLD_SIZE,
                     SENSE_R, FOOD_REGROW, MIN_AGE, MAX_AGE, REPRO_TH, DMG_BASE, DMG_ACT,
                     REPAIR_COST, DMG_COST, DMG_THRUST, DMG_HAZARD, DMG_HAZARD_EXP, died, ready)

        survivors = []
        self.last_deaths = []
        for k, org in enumerate(orgs):
            if died[k]:
                self._unbind(org)
                self.total_deaths += 1
                self.last_deaths.append(org)
            else:
                survivors.append(org)

        # Period-based endogenous reproduction with DNA mutation, in list order under the cap
        pop = len(survivors)
        newborns = []
        for k in np.flatnonzero(ready):
            if pop >= N_MAX:
                break
            org = orgs[k]
            child_dna = mutate_dna(org.dna, seed=int(self.rng.integers(0, 2**31 - 1)))
            if self.lh_frozen:
                child_dna.lh = org.dna.lh.copy()
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            cx = min(max(org.x + math.cos(ang) * (org.radius * 2.2), 2.0), WORLD_SIZE - 2.0)
            cy = min(max(org.y + math.sin(ang) * (org.radius * 2.2), 2.0), WORLD_SIZE - 2.0)
            child = build_organism(
                self.next_oid, child_dna, cx, cy,
                hd=float(self.rng.uniform(-math.pi, math.pi)),
                gen=org.gen + 1, energy=REPRO_COST,
            )
            self.next_oid += 1
            org.energy -= REPRO_COST
            if aging == 1:
                q = 0.5 if self.lh_inert else damage_share(org.dna)
                d = org.damage
                child.damage = q * d
                org.damage = (1.0 - q) * d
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

        if self.lh_shuffle > 0 and self.tick % self.lh_shuffle == 0:
            genes = [o.dna.lh for o in self.orgs]
            for o, i in zip(self.orgs, self.lh_rng.permutation(len(genes))):
                o.dna.lh = genes[i]

        # Food regrowth
        dead_f = np.flatnonzero(~self.falive)
        if len(dead_f) > 0:
            self.ftimer[dead_f] -= 1
            respawn = dead_f[self.ftimer[dead_f] <= 0]
            if len(respawn) > 0:
                self.fx[respawn] = self.rng.uniform(3.0, WORLD_SIZE - 3.0, len(respawn)).astype(np.float32)
                self.fy[respawn] = self.rng.uniform(3.0, WORLD_SIZE - 3.0, len(respawn)).astype(np.float32)
                self.falive[respawn] = True
