"""Embodied multi-agent 2D ecosystem driven by the 15-parameter developmental recipe.

Each organism grows its own 2D cell grid from DevDNA (15 floats). Every cell acts as:
  - Body mass & metabolic cost (more cells -> larger radius & storage, higher upkeep)
  - Boundary sensor (cells with < 4 neighbors sense food/walls along their outward normal)
  - Nerve-net neuron (activity a_i ripples across adjacent weights w_ij = u_i * v_j)
  - Cilia actuator (cell activity at relative offset (rx_i, ry_i) creates thrust & torque)
"""
from dataclasses import dataclass, field
import math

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


@dataclass
class Organism:
    oid: int
    dna: DevDNA
    x: float
    y: float
    hd: float
    gen: int = 0
    age: int = 0
    energy: float = 0.65
    hp: float = 1.0
    repro_cd: int = 80
    eaten: int = 0
    # Developed body arrays
    rx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    ry: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    nx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    ny: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    is_boundary: np.ndarray = field(default_factory=lambda: np.zeros(0, np.bool_))
    u: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    v: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    act: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    W_net: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    radius: float = 0.5
    damage: float = 0.0
    # (5, n) float32 rows [rx, ry, nx, ny, is_boundary] for batched food sensing
    sense_rows: np.ndarray = field(default_factory=lambda: np.zeros((5, 0), np.float32))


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
        sense_rows=np.stack([rx, ry, nx, ny, is_b.astype(np.float32)]).astype(np.float32),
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


class EmbodiedWorld:
    """Shared 2D world where developed organisms sense, swim, eat, die, and reproduce."""

    def __init__(self, seed=0, n_init=N_INIT, aging="cutoff", dmg_scale=1.0, lh_inert=False,
                 lh_frozen=False, lh_shuffle=0):
        """aging: see AGING_MODES. Damage mode only: dmg_scale multiplies damage input
        (stress level); lh_inert pins repair and damage share to their midpoints while the
        life-history genes still mutate, as a drift control for those genes. lh_frozen
        copies life-history genes unmutated to children (competition assays); the RNG is
        consumed exactly as without it. lh_shuffle > 0 randomly permutes life-history genes
        among all living organisms every lh_shuffle ticks (own RNG), which breaks their linkage
        to body lineages while each gene copy still spreads only through its carriers' births."""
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

        self.orgs: list[Organism] = []
        for _ in range(n_init):
            self._spawn_random()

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

    def _sense_food(self, fx_a, fy_a, sense_r):
        """Boundary-cell food signals for all organisms, from tick-start state.

        Element-wise the same float32 arithmetic as sensing one organism at a time: each
        boundary cell gets 1.4 * max over food within sense_r of
        max(0, align) * max(0, 1 - dist / sense_r); other cells get 0.

        Returns (ext_all, near_food, near_lo, near_hi): ext_all[k, :n_k] is organism k's
        sensory input, and near_food[near_lo[k]:near_hi[k]] are the snapshot indices
        (ascending) of food within sense_r of organism k.
        """
        orgs = self.orgs
        n_org = len(orgs)
        width = max((len(o.u) for o in orgs), default=0)
        ext_all = np.zeros((n_org, width), dtype=np.float32)
        if n_org == 0 or len(fx_a) == 0:
            return ext_all, np.zeros(0, np.intp), [0] * n_org, [0] * n_org

        ox = np.array([o.x for o in orgs], dtype=np.float32)
        oy = np.array([o.y for o in orgs], dtype=np.float32)
        ch = np.array([math.cos(o.hd) for o in orgs], dtype=np.float32)
        sh = np.array([math.sin(o.hd) for o in orgs], dtype=np.float32)
        dx = fx_a[None, :] - ox[:, None]
        dy = fy_a[None, :] - oy[:, None]
        org_i, near_food = np.nonzero(dx * dx + dy * dy < sense_r * sense_r)
        ks = np.arange(n_org)
        near_lo = np.searchsorted(org_i, ks, side="left").tolist()
        near_hi = np.searchsorted(org_i, ks, side="right").tolist()
        if len(org_i) == 0:
            return ext_all, near_food, near_lo, near_hi

        # Nearby food in each organism's body frame: forward (+ry) along (ch, sh), right (+rx) along (sh, -ch)
        n_dx = dx[org_i, near_food]
        n_dy = dy[org_i, near_food]
        bf_y = n_dx * ch[org_i] + n_dy * sh[org_i]
        bf_x = n_dx * sh[org_i] - n_dy * ch[org_i]

        rows = np.zeros((n_org, 5, width), dtype=np.float32)  # rx, ry, nx, ny, is_boundary
        for k, o in enumerate(orgs):
            rows[k, :, :len(o.u)] = o.sense_rows
        rows = rows[org_i]
        vx = bf_x[:, None] - rows[:, 0]
        vy = bf_y[:, None] - rows[:, 1]
        dist = np.sqrt(vx * vx + vy * vy) + 1e-4
        # Directional cosine with outward boundary normal
        align = (vx * rows[:, 2] + vy * rows[:, 3]) / dist
        sig = np.maximum(0.0, align) * np.maximum(0.0, 1.0 - dist / sense_r)
        sig *= rows[:, 4]  # interior and padding cells sense nothing

        # Pairs are grouped by organism (np.nonzero is row-major): max per group
        starts = np.flatnonzero(np.r_[True, org_i[1:] != org_i[:-1]])
        smax = np.maximum.reduceat(sig, starts, axis=0)
        ext_all[org_i[starts]] = (smax.astype(np.float64) * 1.4).astype(np.float32)
        return ext_all, near_food, near_lo, near_hi

    def step(self):
        self.tick += 1
        alive_f_idx = np.flatnonzero(self.falive)
        fx_a = self.fx[alive_f_idx]
        fy_a = self.fy[alive_f_idx]
        sense_r = 9.0

        survivors = []
        newborns = []
        # Live head-count for the N_MAX cap: includes organisms not yet processed this tick,
        # so the cap holds regardless of where in the list a parent sits.
        pop = len(self.orgs)

        # Food sensing reads only tick-start positions, headings and the tick-start food
        # snapshot, so it is computed for every organism at once.
        ext_all, near_food, near_lo, near_hi = self._sense_food(fx_a, fy_a, sense_r)
        damage_mode = self.aging == "damage"
        cutoff_mode = self.aging == "cutoff"

        for k, org in enumerate(self.orgs):
            n = len(org.u)
            x0, y0 = org.x, org.y

            # 1. External sensory input into boundary cells (see _sense_food)
            ext = ext_all[k, :n]

            # Wall proximity inhibition on boundary cells
            wall_d = min(org.x, WORLD_SIZE - org.x, org.y, WORLD_SIZE - org.y)
            if wall_d < 4.0:
                ext[org.is_boundary] -= (1.0 - wall_d / 4.0) * 0.6

            # Internal hunger cue diffused weakly to all cells
            ext += (0.5 - org.energy) * 0.25

            # 2. Nerve-net wave propagation: a(t+1) = tanh(W_net @ a(t) + ext)
            org.act = np.tanh(org.W_net @ org.act + ext).astype(np.float32)

            # 3. Cilia propulsion & torque from cell geometry (no hardcoded motor neurons)
            forces = 0.5 * (org.act + 1.0)  # [0, 1] per cell
            mass = max(float(n), 1.0)
            thrust = float(forces.sum()) / (mass ** 0.78) * 0.18
            if damage_mode:
                thrust *= 1.0 - DMG_THRUST * org.damage
            # Left cells (rx < 0) pushing forward turn right (-hd); right cells (rx > 0) turn left (+hd)
            torque = float((org.rx * forces).sum()) / (mass ** 0.9) * 0.55
            torque = max(-0.3, min(0.3, torque))

            org.hd = (org.hd + torque + math.pi) % (2.0 * math.pi) - math.pi
            nx_p = org.x + math.cos(org.hd) * thrust
            ny_p = org.y + math.sin(org.hd) * thrust
            margin = org.radius + 0.5
            org.x = min(max(nx_p, margin), WORLD_SIZE - margin)
            org.y = min(max(ny_p, margin), WORLD_SIZE - margin)

            # 4. Metabolism (scales with cell count N -> smaller bodies are cheaper)
            cost = 0.0007 + 0.00009 * n + 0.0012 * thrust * thrust
            if damage_mode:
                r = REPAIR_MAX * 0.5 if self.lh_inert else repair_rate(org.dna)
                cost = cost * (1.0 + DMG_COST * org.damage) + REPAIR_COST * r
                org.damage = damage_step(org.damage, thrust, r, self.dmg_scale)
            org.energy -= cost

            # 5. Eating on contact if boundary activity > 0
            eat_r2 = (org.radius + 0.65) ** 2
            if len(fx_a) > 0:
                # Food in eating range now lay within sense_r of the tick-start position
                # whenever the move was short enough (triangle inequality), so only that
                # ascending-index subset is searched; otherwise fall back to a full scan.
                if org.radius + 0.65 + math.hypot(org.x - x0, org.y - y0) + 0.01 < sense_r:
                    cand = near_food[near_lo[k]:near_hi[k]]
                else:
                    cand = np.arange(len(fx_a))
                dx_f = fx_a[cand] - org.x
                dy_f = fy_a[cand] - org.y
                hits = np.flatnonzero(dx_f * dx_f + dy_f * dy_f < eat_r2)
                if len(hits) > 0:
                    b_act = org.act[org.is_boundary]
                    if len(b_act) == 0 or float(b_act.max()) > -0.1:
                        f_global = int(alive_f_idx[cand[hits[0]]])
                        if self.falive[f_global]:
                            self.falive[f_global] = False
                            self.ftimer[f_global] = FOOD_REGROW
                            org.energy = min(1.0, org.energy + 0.22)
                            org.eaten += 1

            # 6. Health, aging, death
            if org.energy <= 0.0:
                org.energy = 0.0
                org.hp -= 0.012
            elif org.energy > 0.35:
                org.hp = min(1.0, org.hp + 0.001)

            org.age += 1
            if org.repro_cd > 0:
                org.repro_cd -= 1

            if damage_mode:
                d = org.damage
                died = org.hp <= 0.0 or float(self.rng.random()) < DMG_HAZARD * d ** DMG_HAZARD_EXP
            else:
                died = org.hp <= 0.0 or (cutoff_mode and org.age >= MAX_AGE)
            if died:
                self.total_deaths += 1
                pop -= 1
                continue

            # 7. Period-based endogenous reproduction with DNA mutation
            if (org.age >= MIN_AGE and org.energy >= REPRO_TH and org.repro_cd <= 0
                    and pop < N_MAX):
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
                if damage_mode:
                    q = 0.5 if self.lh_inert else damage_share(org.dna)
                    child.damage = q * org.damage
                    org.damage = (1.0 - q) * org.damage
                org.repro_cd = REPRO_CD
                self.total_births += 1
                pop += 1
                newborns.append(child)

            survivors.append(org)

        self.orgs = survivors + newborns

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
