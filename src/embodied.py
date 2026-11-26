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

WORLD_SIZE = 64.0
N_FOOD = 150
FOOD_REGROW = 70
N_MAX = 48
N_MIN = 8

MIN_AGE = 200
MAX_AGE = 1600
REPRO_TH = 0.85
REPRO_COST = 0.45
REPRO_CD = 140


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


class EmbodiedWorld:
    """Shared 2D world where developed organisms sense, swim, eat, die, and reproduce."""

    def __init__(self, seed=0, n_init=24):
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

        for org in self.orgs:
            n = len(org.u)
            ch = math.cos(org.hd)
            sh = math.sin(org.hd)

            # 1. External sensory input into boundary cells (body frame -> world frame)
            ext = np.zeros(n, dtype=np.float32)
            # Nearby food within sense_r of organism center
            if len(fx_a) > 0:
                dx_f = fx_a - org.x
                dy_f = fy_a - org.y
                d2_f = dx_f * dx_f + dy_f * dy_f
                near = np.flatnonzero(d2_f < sense_r * sense_r)
                if len(near) > 0:
                    # Transform nearby food into body frame: forward (+ry) along (ch, sh), right (+rx) along (sh, -ch)
                    n_dx = dx_f[near]
                    n_dy = dy_f[near]
                    bf_y = n_dx * ch + n_dy * sh      # forward
                    bf_x = n_dx * sh - n_dy * ch      # right
                    for i in range(n):
                        if not org.is_boundary[i]:
                            continue
                        vx = bf_x - org.rx[i]
                        vy = bf_y - org.ry[i]
                        dist = np.sqrt(vx * vx + vy * vy) + 1e-4
                        # Directional cosine with outward boundary normal
                        align = (vx * org.nx[i] + vy * org.ny[i]) / dist
                        sig = np.maximum(0.0, align) * np.maximum(0.0, 1.0 - dist / sense_r)
                        ext[i] += float(sig.max()) * 1.4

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
            org.energy -= cost

            # 5. Eating on contact if boundary activity > 0
            eat_r2 = (org.radius + 0.65) ** 2
            if len(fx_a) > 0:
                dx_f = fx_a - org.x
                dy_f = fy_a - org.y
                hits = np.flatnonzero(dx_f * dx_f + dy_f * dy_f < eat_r2)
                if len(hits) > 0:
                    b_act = org.act[org.is_boundary]
                    if len(b_act) == 0 or float(b_act.max()) > -0.1:
                        f_global = int(alive_f_idx[hits[0]])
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

            if org.hp <= 0.0 or org.age >= MAX_AGE:
                self.total_deaths += 1
                pop -= 1
                continue

            # 7. Period-based endogenous reproduction with DNA mutation
            if (org.age >= MIN_AGE and org.energy >= REPRO_TH and org.repro_cd <= 0
                    and pop < N_MAX):
                child_dna = mutate_dna(org.dna, seed=int(self.rng.integers(0, 2**31 - 1)))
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
                org.repro_cd = REPRO_CD
                self.total_births += 1
                pop += 1
                newborns.append(child)

            survivors.append(org)

        self.orgs = survivors + newborns

        # Gentle abiogenesis guard so sandbox never stays permanently empty
        while len(self.orgs) < N_MIN:
            self._spawn_random()

        # Food regrowth
        dead_f = np.flatnonzero(~self.falive)
        if len(dead_f) > 0:
            self.ftimer[dead_f] -= 1
            respawn = dead_f[self.ftimer[dead_f] <= 0]
            if len(respawn) > 0:
                self.fx[respawn] = self.rng.uniform(3.0, WORLD_SIZE - 3.0, len(respawn)).astype(np.float32)
                self.fy[respawn] = self.rng.uniform(3.0, WORLD_SIZE - 3.0, len(respawn)).astype(np.float32)
                self.falive[respawn] = True
