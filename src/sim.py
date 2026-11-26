"""Numba multi-agent ecosystem simulation with period-based endogenous natural selection."""
import math
import os
from pathlib import Path

import numpy as np
from numba import njit

from .constants import *  # noqa: F401,F403

# Purge stale Numba caches whenever constants.py is modified.
_HERE = Path(__file__).parent
_CONST_MTIME = (_HERE / "constants.py").stat().st_mtime
for _cache_file in _HERE.rglob("*.nb[ic]"):
    if _cache_file.stat().st_mtime < _CONST_MTIME:
        try:
            os.remove(_cache_file)
        except OSError:
            pass

FM = {"nsz", "arcp", "contract", "afn", "reassoc"}


@njit(fastmath=FM, cache=True, inline="always")
def sample_sdf(sdf, x, y):
    gx = x / CELL
    gy = y / CELL
    if gx < 0.0:
        gx = 0.0
    elif gx > G - 1.001:
        gx = G - 1.001
    if gy < 0.0:
        gy = 0.0
    elif gy > G - 1.001:
        gy = G - 1.001
    i = int(gx)
    j = int(gy)
    fx = gx - i
    fy = gy - j
    return (sdf[j, i] * (1.0 - fx) * (1.0 - fy)
            + sdf[j, i + 1] * fx * (1.0 - fy)
            + sdf[j + 1, i] * (1.0 - fx) * fy
            + sdf[j + 1, i + 1] * fx * fy)


@njit(fastmath=FM, cache=True, inline="always")
def wrap_angle(a):
    while a > math.pi:
        a -= TWO_PI
    while a < -math.pi:
        a += TWO_PI
    return a


@njit(fastmath=FM, cache=True, inline="always")
def meal_bin(k):
    if k < 3:
        return 0
    if k < 6:
        return 1
    if k < 10:
        return 2
    if k < 15:
        return 3
    return 4


@njit(fastmath=FM, cache=True, inline="always")
def has_los(sdf, x0, y0, x1, y1):
    """Fast sphere-traced line-of-sight check between two points."""
    dx = x1 - x0
    dy = y1 - y0
    total = math.sqrt(dx * dx + dy * dy)
    if total < 1e-4:
        return True
    ux = dx / total
    uy = dy / total
    dist = 0.0
    while dist < total:
        d = sample_sdf(sdf, x0 + ux * dist, y0 + uy * dist)
        if d < 0.05:
            return False
        dist += max(d, 0.25)
    return True


@njit(fastmath=FM, cache=True)
def step_world(t, sdf, tables, flip_period,
               fxs, fys, ftype, falive, ftimer,
               alive, strat, ax, ay, hd, energy, hp, age, repro_cd,
               dhp, de, last_eaten, meals, mem,
               births, deaths, strat_tord, strat_nord):
    """Advance the shared multi-agent ecosystem by one tick."""
    regime = (t // flip_period) % tables.shape[0] if flip_period > 0 else 0

    # 1. Per-agent learning update, steering, locomotion, metabolism
    eat_intent = np.zeros(N_MAX, np.bool_)
    for i in range(N_MAX):
        if not alive[i]:
            continue

        st = strat[i]

        # Oracle lifetime learning from 1-tick delayed dHP / dE
        if st == STRAT_ORACLE:
            for k in range(K_TYPES):
                mem[i, k] *= 0.9995
            le = last_eaten[i]
            if le >= 0:
                outcome = 1.0 if (dhp[i] >= -0.02 and de[i] > 0.0) else -1.0
                mem[i, le] = 0.25 * mem[i, le] + 0.75 * outcome

        # Scan visible shared food
        best_d = VIS
        best_ang = 0.0
        found = False
        # Hunger-driven exploration threshold for Oracle when mid-life flip invalidates old knowledge
        mem_th = -0.15 if energy[i] >= 0.35 else -0.85

        for f in range(N_FOOD):
            if not falive[f]:
                continue
            k = ftype[f]
            if st == STRAT_ORACLE and mem[i, k] < mem_th:
                continue
            if st == STRAT_FIXED and k >= 2:
                continue
            rx = fxs[f] - ax[i]
            ry = fys[f] - ay[i]
            d2 = rx * rx + ry * ry
            if d2 >= best_d * best_d:
                continue
            d = math.sqrt(d2)
            rel = wrap_angle(math.atan2(ry, rx) - hd[i])
            if abs(rel) > 0.5 * FOV:
                continue
            if has_los(sdf, ax[i], ay[i], fxs[f], fys[f]):
                best_d = d
                best_ang = rel
                found = True

        # Steering: seek acceptable food, otherwise cruise & avoid walls
        d_front = sample_sdf(sdf, ax[i] + math.cos(hd[i]) * 2.5, ay[i] + math.sin(hd[i]) * 2.5)
        if d_front < 1.2:
            d_l = sample_sdf(sdf, ax[i] + math.cos(hd[i] + 0.7) * 2.5, ay[i] + math.sin(hd[i] + 0.7) * 2.5)
            d_r = sample_sdf(sdf, ax[i] + math.cos(hd[i] - 0.7) * 2.5, ay[i] + math.sin(hd[i] - 0.7) * 2.5)
            turn = TURN_MAX if d_l >= d_r else -TURN_MAX
            thrust = 0.5
        elif found:
            turn = best_ang
            if turn > TURN_MAX:
                turn = TURN_MAX
            elif turn < -TURN_MAX:
                turn = -TURN_MAX
            thrust = 1.0 if abs(best_ang) < 0.8 else 0.5
        else:
            turn = (np.random.random() - 0.5) * 0.4 * TURN_MAX
            thrust = 0.75

        eat_intent[i] = True

        # Locomotion
        hd[i] = wrap_angle(hd[i] + turn)
        v = thrust * VMAX
        nx = ax[i] + math.cos(hd[i]) * v
        ny = ay[i] + math.sin(hd[i]) * v
        if sample_sdf(sdf, nx, ny) > AGENT_R:
            ax[i] = nx
            ay[i] = ny

        # Metabolism
        e_prev = energy[i]
        hp_prev = hp[i]
        energy[i] -= METAB + MOVE_COST * thrust * thrust
        last_eaten[i] = -1

        # Store prev values in dhp/de temporarily; finalize after eating & health
        dhp[i] = hp_prev
        de[i] = e_prev

    # 2. Shared food consumption (rotated order avoids slot-index tie bias)
    for step_idx in range(N_MAX):
        i = (step_idx + t) % N_MAX
        if not alive[i] or not eat_intent[i]:
            continue
        st = strat[i]
        mem_th = -0.15 if energy[i] >= 0.35 else -0.85
        for f in range(N_FOOD):
            if not falive[f]:
                continue
            rx = fxs[f] - ax[i]
            ry = fys[f] - ay[i]
            if rx * rx + ry * ry < EAT_R * EAT_R:
                k = ftype[f]
                if st == STRAT_ORACLE and mem[i, k] < mem_th:
                    continue
                if st == STRAT_FIXED and k >= 2:
                    continue
                val = tables[regime, k]
                obin = meal_bin(meals[i])
                meals[i] += 1
                last_eaten[i] = k
                if val > 0.0:
                    energy[i] = min(1.0, energy[i] + E_FOOD * val)
                    strat_nord[st, obin] += 1
                else:
                    hp[i] -= TOX_DMG * (-val)
                    energy[i] = max(0.0, energy[i] - TOX_E * (-val))
                    strat_tord[st, obin] += 1
                falive[f] = False
                ftimer[f] = REGROW
                break

    # 3. Health, death, aging, and period-based endogenous reproduction
    for i in range(N_MAX):
        if not alive[i]:
            continue
        hp_prev = dhp[i]
        e_prev = de[i]

        if energy[i] <= 0.0:
            energy[i] = 0.0
            hp[i] -= STARVE_DMG
        elif energy[i] > REGEN_E:
            hp[i] = min(1.0, hp[i] + REGEN)

        dhp[i] = hp[i] - hp_prev
        de[i] = energy[i] - e_prev

        age[i] += 1
        if repro_cd[i] > 0:
            repro_cd[i] -= 1

        # Death (damage or senescence)
        if hp[i] <= 0.0 or age[i] >= MAX_AGE:
            alive[i] = False
            deaths[strat[i]] += 1
            continue

        # Endogenous reproduction (minimum lifetime + energy & HP criterion)
        if (age[i] >= MIN_AGE and energy[i] >= REPRO_TH
                and hp[i] >= REPRO_HP and repro_cd[i] <= 0):
            slot = -1
            for c in range(N_MAX):
                if not alive[c]:
                    slot = c
                    break
            if slot >= 0:
                cx = ax[i]
                cy = ay[i]
                for _ in range(12):
                    ang = np.random.random() * TWO_PI
                    tx = ax[i] + math.cos(ang) * 1.5
                    ty = ay[i] + math.sin(ang) * 1.5
                    if sample_sdf(sdf, tx, ty) > AGENT_R:
                        cx = tx
                        cy = ty
                        break
                alive[slot] = True
                strat[slot] = strat[i]
                ax[slot] = cx
                ay[slot] = cy
                hd[slot] = np.random.random() * TWO_PI - math.pi
                energy[slot] = E_CHILD
                hp[slot] = HP0
                age[slot] = 0
                repro_cd[slot] = REPRO_CD
                dhp[slot] = 0.0
                de[slot] = 0.0
                last_eaten[slot] = -1
                meals[slot] = 0
                # Darwinian inheritance: lifetime memory resets to 0
                for k in range(K_TYPES):
                    mem[slot, k] = 0.0

                energy[i] -= REPRO_COST
                repro_cd[i] = REPRO_CD
                births[strat[i]] += 1

    # 4. Shared food regrowth
    for f in range(N_FOOD):
        if not falive[f]:
            ftimer[f] -= 1
            if ftimer[f] <= 0:
                rx = fxs[f]
                ry = fys[f]
                for _ in range(30):
                    tx = np.random.random() * WSIZE
                    ty = np.random.random() * WSIZE
                    if sample_sdf(sdf, tx, ty) > 1.0:
                        rx = tx
                        ry = ty
                        break
                fxs[f] = rx
                fys[f] = ry
                falive[f] = True


@njit(fastmath=FM, cache=True)
def run_eco(sdf, food_pos, food_type, tables, flip_period,
            init_strat, init_x, init_y, init_hd, seed, T, sample_every):
    """Run a multi-agent ecosystem for T ticks and return population & learning stats."""
    np.random.seed(seed)

    fxs = food_pos[:, 0].copy()
    fys = food_pos[:, 1].copy()
    ftype = food_type.copy()
    falive = np.ones(N_FOOD, np.bool_)
    ftimer = np.zeros(N_FOOD, np.int32)

    alive = np.zeros(N_MAX, np.bool_)
    strat = np.zeros(N_MAX, np.int32)
    ax = np.zeros(N_MAX, np.float32)
    ay = np.zeros(N_MAX, np.float32)
    hd = np.zeros(N_MAX, np.float32)
    energy = np.zeros(N_MAX, np.float32)
    hp = np.zeros(N_MAX, np.float32)
    age = np.zeros(N_MAX, np.int32)
    repro_cd = np.zeros(N_MAX, np.int32)
    dhp = np.zeros(N_MAX, np.float32)
    de = np.zeros(N_MAX, np.float32)
    last_eaten = np.full(N_MAX, -1, np.int32)
    meals = np.zeros(N_MAX, np.int32)
    mem = np.zeros((N_MAX, K_TYPES), np.float32)

    n0 = min(len(init_strat), N_MAX)
    for i in range(n0):
        alive[i] = True
        strat[i] = init_strat[i]
        ax[i] = init_x[i]
        ay[i] = init_y[i]
        hd[i] = init_hd[i]
        energy[i] = E0
        hp[i] = HP0

    births = np.zeros(N_STRATS, np.int64)
    deaths = np.zeros(N_STRATS, np.int64)
    strat_tord = np.zeros((N_STRATS, NORD), np.int64)
    strat_nord = np.zeros((N_STRATS, NORD), np.int64)

    n_samples = T // sample_every + 1
    pop_hist = np.zeros((n_samples, N_STRATS), np.int32)
    s_idx = 0

    for t in range(T):
        if t % sample_every == 0:
            for i in range(N_MAX):
                if alive[i]:
                    pop_hist[s_idx, strat[i]] += 1
            s_idx += 1

        step_world(t, sdf, tables, flip_period,
                   fxs, fys, ftype, falive, ftimer,
                   alive, strat, ax, ay, hd, energy, hp, age, repro_cd,
                   dhp, de, last_eaten, meals, mem,
                   births, deaths, strat_tord, strat_nord)

    if s_idx < n_samples:
        for i in range(N_MAX):
            if alive[i]:
                pop_hist[s_idx, strat[i]] += 1

    return pop_hist, births, deaths, strat_tord, strat_nord
