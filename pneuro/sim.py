"""Numba kernels: neural cores + ecosystem episode + population-parallel batch.

Design notes
------------
* One episode = one agent living alone in one procedurally generated world.
  The batch kernel runs (population x worlds) episodes with ``prange`` so all
  CPU cores are busy; every member of a generation sees the *same* worlds and
  seeds (common random numbers -> lower-variance selection).
* Static terrain is pre-baked into grids; walls are a signed distance field so
  vision rays use sphere tracing (a handful of SDF lookups per ray).
* All parameter / state arrays are float32. Parameters are a flat vector whose
  layout (offsets) is computed in ``models.py``.
"""
import glob
import math
import os

import numpy as np
from numba import njit, prange

from . import constants as _constants
from .constants import *  # noqa: F401,F403  (compile-time constants)


def _purge_stale_numba_cache():
    """Remove cached .nbi/.nbc files older than constants.py before @njit loads them."""
    const_mtime = os.path.getmtime(_constants.__file__)
    cache_dir = os.path.join(os.path.dirname(__file__), "__pycache__")
    for path in glob.glob(os.path.join(cache_dir, "*.nb[ic]")):
        if os.path.getmtime(path) < const_mtime:
            try:
                os.remove(path)
            except OSError:
                pass


_purge_stale_numba_cache()

FM = {"nsz", "arcp", "contract", "afn", "reassoc"}  # fastmath without nnan/ninf


# ============================================================ small helpers
@njit(fastmath=FM, cache=True, inline="always")
def sigm(z):
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


@njit(fastmath=FM, cache=True, inline="always")
def softplus(z):
    if z > 20.0:
        return z
    return math.log1p(math.exp(z))


@njit(fastmath=FM, cache=True, inline="always")
def sample(grid, x, y):
    """Bilinear sample of a G x G grid at world coords (x, y). grid[row=y, col=x]."""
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
    return (grid[j, i] * (1.0 - fx) * (1.0 - fy) + grid[j, i + 1] * fx * (1.0 - fy)
            + grid[j + 1, i] * (1.0 - fx) * fy + grid[j + 1, i + 1] * fx * fy)


@njit(fastmath=FM, cache=True, inline="always")
def wrap_angle(a):
    while a > math.pi:
        a -= TWO_PI
    while a < -math.pi:
        a += TWO_PI
    return a


# ============================================================ neural cores
@njit(fastmath=FM, cache=True)
def fwd_mlp(p, off, D, H, x, h1, h2, out, plastic, De, Hm):
    W1 = off[0]; b1 = off[1]; W2 = off[2]; b2 = off[3]; Wo = off[4]; bo = off[5]
    alpha = off[6]
    for i in range(H):
        s = p[b1 + i]
        base = W1 + i * D
        if plastic:
            al = p[alpha + i]
            for j in range(De):
                s += (p[base + j] + al * Hm[i, j]) * x[j]
            for j in range(De, D):
                s += p[base + j] * x[j]
        else:
            for j in range(D):
                s += p[base + j] * x[j]
        h1[i] = math.tanh(s)
    for i in range(H):
        s = p[b2 + i]
        base = W2 + i * H
        for j in range(H):
            s += p[base + j] * h1[j]
        h2[i] = math.tanh(s)
    for o in range(N_OUT):
        s = p[bo + o]
        base = Wo + o * H
        for j in range(H):
            s += p[base + j] * h2[j]
        out[o] = s


@njit(fastmath=FM, cache=True)
def fwd_gru(p, off, D, H, x, h, z, r, hn, out):
    Wz = off[0]; Uz = off[1]; bz = off[2]
    Wr = off[3]; Ur = off[4]; br = off[5]
    Wh = off[6]; Uh = off[7]; bh = off[8]
    Wo = off[9]; bo = off[10]
    for i in range(H):
        sz = p[bz + i]
        sr = p[br + i]
        for j in range(D):
            sz += p[Wz + i * D + j] * x[j]
            sr += p[Wr + i * D + j] * x[j]
        for j in range(H):
            sz += p[Uz + i * H + j] * h[j]
            sr += p[Ur + i * H + j] * h[j]
        z[i] = sigm(sz)
        r[i] = sigm(sr)
    for i in range(H):
        s = p[bh + i]
        for j in range(D):
            s += p[Wh + i * D + j] * x[j]
        for j in range(H):
            s += p[Uh + i * H + j] * r[j] * h[j]
        hn[i] = math.tanh(s)
    for i in range(H):
        h[i] = (1.0 - z[i]) * hn[i] + z[i] * h[i]
    for o in range(N_OUT):
        s = p[bo + o]
        for j in range(H):
            s += p[Wo + o * H + j] * h[j]
        out[o] = s


@njit(fastmath=FM, cache=True)
def fwd_pyr(p, off, mode, De, Di, N, B, K, mask, x, yprev, y, sN, aN, dbr, Hb, out):
    """Two-compartment pyramidal layer.

    basal  : B dendritic branches per neuron, each a sparse (K inputs) subunit over
             the *external* senses. First half of the branches use a sigmoidal
             NMDA-like nonlinearity (Poirazi 2003); second half use a
             non-monotonic dCaAP-like bump (Gidon 2020) that can compute XOR.
    apical : internal state (energy, HP, temperature, dHP, dE) + the layer's own
             previous output as top-down context.
    soma   : BAC-firing style coincidence (Larkum 2013): basal drive is necessary,
             apical input multiplicatively boosts it into a "burst".
             mode == ARCH_PYR_ADD is the ablation where the two streams are summed.
    """
    Wb = off[0]; bb = off[1]; cb = off[2]; bs = off[3]
    Wa = off[4]; ba = off[5]; beta = off[6]; Wo = off[7]; bo = off[8]
    alpha = off[9]
    plastic = mode == ARCH_PYR_HEBB
    halfB = B // 2
    C = Di + N
    for n in range(N):
        bsum = p[bs + n]
        for b in range(B):
            nb = n * B + b
            z = p[bb + nb]
            if plastic:
                al = p[alpha + nb]
                for k in range(K):
                    z += (p[Wb + nb * K + k] + al * Hb[n, b, k]) * x[mask[n, b, k]]
            else:
                for k in range(K):
                    z += p[Wb + nb * K + k] * x[mask[n, b, k]]
            if b < halfB:
                d = sigm(z)
            else:
                d = math.exp(-(z - 1.0) * (z - 1.0))
            dbr[n, b] = d
            bsum += p[cb + nb] * d
        A = p[ba + n]
        for j in range(Di):
            A += p[Wa + n * C + j] * x[De + j]
        for j in range(N):
            A += p[Wa + n * C + Di + j] * yprev[j]
        s = sigm(bsum)
        a = sigm(A)
        sN[n] = s
        aN[n] = a
        if mode == ARCH_PYR_ADD:
            y[n] = sigm(bsum + A)
        else:
            bt = softplus(p[beta + n])
            y[n] = s * (1.0 + bt * a) / (1.0 + bt)
    for o in range(N_OUT):
        acc = p[bo + o]
        for j in range(N):
            acc += p[Wo + o * N + j] * y[j]
        out[o] = acc
    for j in range(N):
        yprev[j] = y[j]


@njit(fastmath=FM, cache=True)
def hebb_apply(p, off, De, Di, N, B, K, x, Hb, El):
    """Three-factor plasticity, step 1 (start of tick, before the forward pass):
    H += eta * m_n * E, with neuromodulator m_n = tanh(Wm . internal + bm).
    The internal state now carries dHP / dEnergy caused by the previous action,
    so m tells each cell whether what it was just doing was good or bad."""
    Wm = off[10]; bm = off[11]; ei = off[12]
    eta = 0.2 * sigm(p[ei])
    for n in range(N):
        m = p[bm + n]
        for j in range(Di):
            m += p[Wm + n * Di + j] * x[De + j]
        m = math.tanh(m)
        em = eta * m
        for b in range(B):
            for k in range(K):
                h = Hb[n, b, k] + em * El[n, b, k]
                if h > 1.0:
                    h = 1.0
                elif h < -1.0:
                    h = -1.0
                Hb[n, b, k] = h


@njit(fastmath=FM, cache=True)
def hebb_elig(N, B, K, mask, x, sN, aN, dbr, El):
    """Step 2 (after the forward pass): eligibility
    E = lambda*E + [c_n > th] * c_n * d_branch * x_pre, with c_n = soma * apical
    (BAC coincidence). Only synapses of cells whose basal AND apical compartments
    are co-active become eligible -> "update only on coincident firing"."""
    for n in range(N):
        c = sN[n] * aN[n]
        gate = c if c > COINC_TH else 0.0
        for b in range(B):
            gd = gate * dbr[n, b]
            for k in range(K):
                El[n, b, k] = ELIG_DECAY * El[n, b, k] + gd * x[mask[n, b, k]]


@njit(fastmath=FM, cache=True)
def hebb_mlp_apply(p, off, De, Di, H, x, Hm, Em):
    """Point-neuron control for the plasticity rule: the same three-factor update
    as hebb_apply (per-unit neuromodulator m from the internal state, H += eta*m*E,
    w_eff = w + alpha*H) on the hidden-1 synapses from the external senses."""
    Wm = off[7]; bm = off[8]; ei = off[9]
    eta = 0.2 * sigm(p[ei])
    for i in range(H):
        m = p[bm + i]
        for j in range(Di):
            m += p[Wm + i * Di + j] * x[De + j]
        em = eta * math.tanh(m)
        for j in range(De):
            h = Hm[i, j] + em * Em[i, j]
            if h > 1.0:
                h = 1.0
            elif h < -1.0:
                h = -1.0
            Hm[i, j] = h


@njit(fastmath=FM, cache=True)
def hebb_mlp_elig(H, De, x, h1, Em):
    """Plain pre x post eligibility: a point neuron has no apical compartment, so
    there is no coincidence gate - this is the only difference from hebb_elig."""
    for i in range(H):
        hi = h1[i]
        for j in range(De):
            Em[i, j] = ELIG_DECAY * Em[i, j] + hi * x[j]


# ============================================================ one episode
@njit(cache=True, inline="always")
def meal_bin(k):
    """Meal-order bin of the (k+1)-th meal: 1-3, 4-6, 7-10, 11-15, 16+."""
    if k < 3:
        return 0
    if k < 6:
        return 1
    if k < 10:
        return 2
    if k < 15:
        return 3
    return 4


@njit(fastmath=FM, cache=True)
def run_episode(p, arch, dims, off, mask,
                hgt, fric, sdf, tbase, wp, food_init, food_type, type_vis, type_val,
                seed, T, stats, do_trace, tr_agent, tr_food, tr_x, tr_neu):
    np.random.seed(seed)
    De = dims[0]; Di = dims[1]; H = dims[2]; N = dims[3]; B = dims[4]; K = dims[5]
    D = De + Di
    Hs = max(H, 1); Ns = max(N, 1); Bs = max(B, 1); Ks = max(K, 1)

    x = np.zeros(D, np.float32)
    out = np.zeros(N_OUT, np.float32)
    h1 = np.zeros(Hs, np.float32); h2 = np.zeros(Hs, np.float32)
    zg = np.zeros(Hs, np.float32); rg = np.zeros(Hs, np.float32)
    yprev = np.zeros(Ns, np.float32); ycur = np.zeros(Ns, np.float32)
    sN = np.zeros(Ns, np.float32); aN = np.zeros(Ns, np.float32)
    dbr = np.zeros((Ns, Bs), np.float32)
    Hb = np.zeros((Ns, Bs, Ks), np.float32)
    El = np.zeros((Ns, Bs, Ks), np.float32)
    Hm = np.zeros((Hs, De), np.float32)
    Em = np.zeros((Hs, De), np.float32)

    nf = int(wp[W_NFOOD])
    fxs = np.empty(nf, np.float32); fys = np.empty(nf, np.float32)
    falive = np.ones(nf, np.bool_)
    ftimer = np.zeros(nf, np.int32)
    for f in range(nf):
        fxs[f] = food_init[f, 0]
        fys[f] = food_init[f, 1]
    regrow = int(wp[W_REGROW])

    ax = wp[W_SX]; ay = wp[W_SY]; hd = wp[W_SH]
    energy = E0; hp = 1.0; tb = 0.0
    dhp = 0.0; de = 0.0
    regime = int(wp[W_REGIME])
    last_change = 0
    flip0 = int(wp[W_FLIP0]); flipp = int(wp[W_FLIPP])
    ice_t = wp[W_ICET]
    metab_m = wp[W_METAB]; tox_m = wp[W_TOXM]

    wall_d = np.zeros(N_RAYS, np.float32)
    food_d = np.zeros(N_RAYS, np.float32)
    food_k = np.zeros(N_RAYS, np.int64)
    taste = np.zeros(N_TASTE, np.float32)
    meals = 0

    for s in range(NSTAT):
        stats[s] = 0.0

    for t in range(T):
        # ---------------- regime flips (toxicity reversal)
        if flip0 >= 0 and t >= flip0 and (t - flip0) % flipp == 0:
            regime = 1 - regime
            last_change = t

        # ---------------- climate
        toff = wp[W_TOFF] + wp[W_SAMP] * math.sin(TWO_PI * t / wp[W_SPER] + wp[W_SPH])
        if ice_t >= 0.0 and t >= ice_t:
            toff += wp[W_ICEMAG] * min(1.0, (t - ice_t) / ICE_RAMP)
        tamb = sample(tbase, ax, ay) + toff

        # ---------------- vision: walls by SDF sphere tracing
        for r in range(N_RAYS):
            ang = hd + FOV * (r / (N_RAYS - 1.0) - 0.5)
            cx = math.cos(ang); cy = math.sin(ang)
            dist = 0.0
            while dist < VIS:
                dd = sample(sdf, ax + cx * dist, ay + cy * dist)
                if dd < 0.05:
                    break
                dist += max(dd, 0.15)
            wall_d[r] = min(dist, VIS)
            food_d[r] = VIS
            food_k[r] = -1
        # ---------------- vision: food per angular sector (occluded by walls)
        for f in range(nf):
            if not falive[f]:
                continue
            rx = fxs[f] - ax; ry = fys[f] - ay
            dist = math.sqrt(rx * rx + ry * ry)
            if dist >= VIS:
                continue
            rel = wrap_angle(math.atan2(ry, rx) - hd)
            sec = (rel / FOV + 0.5) * (N_RAYS - 1.0)
            if sec < -0.5 or sec > N_RAYS - 0.5:
                continue
            r = int(math.floor(sec + 0.5))
            if r < 0:
                r = 0
            elif r >= N_RAYS:
                r = N_RAYS - 1
            if dist < wall_d[r] and dist < food_d[r]:
                food_d[r] = dist
                food_k[r] = food_type[f]

        # ---------------- build observation
        for r in range(N_RAYS):
            o = r * RAY_CH
            x[o] = 1.0 - wall_d[r] / VIS
            if food_k[r] >= 0:
                k = food_k[r]
                x[o + 1] = 1.0 - food_d[r] / VIS
                x[o + 2] = type_vis[k, 0]
                x[o + 3] = type_vis[k, 1]
                x[o + 4] = type_vis[k, 2]
                x[o + 5] = type_vis[k, 3]
            else:
                x[o + 1] = 0.0; x[o + 2] = 0.0; x[o + 3] = 0.0
                x[o + 4] = 0.0; x[o + 5] = 0.0
        o = N_RAYS * RAY_CH
        lx = math.cos(hd + 1.5708); ly = math.sin(hd + 1.5708)
        x[o] = tamb
        x[o + 1] = (sample(tbase, ax + 2 * lx, ay + 2 * ly) - sample(tbase, ax - 2 * lx, ay - 2 * ly)) * 2.0
        h0 = sample(hgt, ax, ay)
        x[o + 2] = (sample(hgt, ax + 2 * math.cos(hd), ay + 2 * math.sin(hd)) - h0) * 0.5
        for j in range(N_TASTE):
            x[o + N_LOCAL + j] = taste[j]
        x[De + 0] = energy * 2.0 - 1.0
        x[De + 1] = hp * 2.0 - 1.0
        x[De + 2] = tb
        x[De + 3] = dhp * 10.0
        x[De + 4] = de * 10.0

        # ---------------- brain
        if arch == ARCH_MLP:
            fwd_mlp(p, off, D, H, x, h1, h2, out, False, De, Hm)
        elif arch == ARCH_MLP_HEBB:
            hebb_mlp_apply(p, off, De, Di, H, x, Hm, Em)
            fwd_mlp(p, off, D, H, x, h1, h2, out, True, De, Hm)
            hebb_mlp_elig(H, De, x, h1, Em)
        elif arch == ARCH_GRU:
            fwd_gru(p, off, D, H, x, h1, zg, rg, h2, out)
        else:
            if arch == ARCH_PYR_HEBB:
                hebb_apply(p, off, De, Di, N, B, K, x, Hb, El)
            fwd_pyr(p, off, arch, De, Di, N, B, K, mask, x, yprev, ycur, sN, aN, dbr, Hb, out)
            if arch == ARCH_PYR_HEBB:
                hebb_elig(N, B, K, mask, x, sN, aN, dbr, El)
        thrust = sigm(out[0])
        eat = out[2] > 0.0
        turn = math.tanh(out[1])

        # ---------------- trace (viewer)
        if do_trace:
            tr_agent[t, 0] = ax; tr_agent[t, 1] = ay; tr_agent[t, 2] = hd
            tr_agent[t, 3] = energy; tr_agent[t, 4] = hp; tr_agent[t, 5] = tb
            tr_agent[t, 6] = tamb; tr_agent[t, 7] = thrust; tr_agent[t, 8] = regime
            tr_agent[t, 9] = sigm(out[2])
            for f in range(nf):
                tr_food[t, f, 0] = fxs[f]; tr_food[t, f, 1] = fys[f]
                tr_food[t, f, 2] = 1.0 if falive[f] else 0.0
            for j in range(D):
                tr_x[t, j] = x[j]
            if arch == ARCH_MLP or arch == ARCH_GRU or arch == ARCH_MLP_HEBB:
                for j in range(H):
                    tr_neu[t, j] = h1[j]
                    tr_neu[t, H + j] = zg[j] if arch == ARCH_GRU else h2[j]
                if arch == ARCH_MLP_HEBB:
                    for j in range(H):
                        acc = 0.0
                        for k in range(De):
                            acc += abs(Hm[j, k])
                        tr_neu[t, 2 * H + j] = acc / De
            else:
                q = 0
                for n in range(N):
                    for b in range(B):
                        tr_neu[t, q] = dbr[n, b]; q += 1
                for n in range(N):
                    tr_neu[t, q] = sN[n]; q += 1
                for n in range(N):
                    tr_neu[t, q] = aN[n]; q += 1
                for n in range(N):
                    tr_neu[t, q] = ycur[n]; q += 1
                for n in range(N):
                    tr_neu[t, q] = sN[n] * aN[n]; q += 1
                for n in range(N):
                    for b in range(B):
                        acc = 0.0
                        for k in range(K):
                            acc += abs(Hb[n, b, k])
                        tr_neu[t, q] = acc / K; q += 1

        # ---------------- locomotion on terrain
        hd = wrap_angle(hd + turn * TURN_MAX)
        cx = math.cos(hd); cy = math.sin(hd)
        v = thrust * VMAX * (1.0 - FRIC_K * sample(fric, ax, ay))
        dh = 0.0
        if v > 1e-4:
            h1n = sample(hgt, ax + cx * v, ay + cy * v)
            grade = (h1n - h0) / v
            if grade > 0.0:
                v = v / (1.0 + SLOPE_K * grade)
            nx = ax + cx * v; ny = ay + cy * v
            if sample(sdf, nx, ny) > AGENT_R:
                dh = sample(hgt, nx, ny) - h0
                ax = nx; ay = ny
                stats[S_DIST] += v

        # ---------------- physiology
        tb += TB_RATE * (tamb + ACT_HEAT * thrust - tb)
        e_prev = energy; hp_prev = hp
        cold = -tb - TB_BAND
        cost = METAB + MOVE_COST * thrust * thrust + UPHILL_COST * max(dh, 0.0)
        if cold > 0.0:
            cost += COLD_COST * cold
        energy -= cost * metab_m

        # ---------------- eating (contact)
        tbin = t * NW // T
        sbin = min((t - last_change) // SINCE_W, NSINCE - 1)
        for j in range(N_TASTE):
            taste[j] = 0.0
        for f in range(nf):
            if not falive[f]:
                continue
            rx = fxs[f] - ax; ry = fys[f] - ay
            if eat and rx * rx + ry * ry < EAT_R * EAT_R:
                val = type_val[regime, food_type[f]]
                obin = meal_bin(meals)
                meals += 1
                for j in range(N_TASTE):
                    taste[j] = type_vis[food_type[f], j]
                if val > 0.0:
                    ne = min(1.0, energy + E_FOOD * val)
                    stats[S_GAIN] += max(ne - energy, 0.0)
                    energy = ne
                    stats[S_NUT] += 1.0
                    stats[S_NBIN + tbin] += 1.0
                    stats[S_NSINCE + sbin] += 1.0
                    stats[S_NORD + obin] += 1.0
                else:
                    dmg = TOX_DMG * (-val) * tox_m
                    hp -= dmg
                    energy = max(0.0, energy - TOX_E * (-val) * tox_m)
                    stats[S_DMG_TOX] += dmg
                    stats[S_TOX] += 1.0
                    stats[S_TBIN + tbin] += 1.0
                    stats[S_TSINCE + sbin] += 1.0
                    stats[S_TORD + obin] += 1.0
                falive[f] = False
                ftimer[f] = regrow
        # ---------------- regrowth
        for f in range(nf):
            if not falive[f]:
                ftimer[f] -= 1
                if ftimer[f] <= 0:
                    for _ in range(30):
                        rx = np.random.random() * WSIZE
                        ry = np.random.random() * WSIZE
                        if sample(sdf, rx, ry) > 1.0:
                            break
                    fxs[f] = rx; fys[f] = ry
                    falive[f] = True

        # ---------------- health
        if energy <= 0.0:
            energy = 0.0
            hp -= STARVE_DMG
            stats[S_DMG_STARVE] += STARVE_DMG
        excess = abs(tb) - TB_BAND
        if excess > 0.0:
            hp -= TEMP_DMG * excess
            stats[S_DMG_TEMP] += TEMP_DMG * excess
        elif energy > 0.3:
            hp = min(1.0, hp + REGEN)
        dhp = hp - hp_prev
        de = energy - e_prev
        stats[S_ALIVE] = t + 1
        if hp <= 0.0:
            hp = 0.0
            break

    stats[S_E] = energy
    stats[S_HP] = hp


# ============================================================ population batch
@njit(parallel=True, cache=True)
def run_batch(P, arch, dims, off, mask, hgt, fric, sdf, tbase, wp, food_init, food_type,
              type_vis, type_val, seeds, T, stats):
    npop = P.shape[0]
    ne = wp.shape[0]
    for job in prange(npop * ne):
        i = job // ne
        e = job % ne
        da = np.zeros((1, TRACE_CH), np.float32)
        dfood = np.zeros((1, 1, 3), np.float32)
        dx = np.zeros((1, 1), np.float32)
        dn = np.zeros((1, 1), np.float32)
        run_episode(P[i], arch, dims, off, mask, hgt[e], fric[e], sdf[e], tbase[e], wp[e],
                    food_init[e], food_type[e], type_vis[e], type_val[e], seeds[e], T,
                    stats[i, e], False, da, dfood, dx, dn)


# ============================================================ python wrappers
def simulate(P, spec, worlds, T):
    """Evaluate a population P[pop, n_params] on stacked worlds -> stats[pop, E, NSTAT]."""
    P = np.ascontiguousarray(P, dtype=np.float32)
    stats = np.zeros((P.shape[0], worlds["wp"].shape[0], NSTAT), np.float32)
    run_batch(P, spec.arch_id, spec.dims, spec.off, spec.mask,
              worlds["hgt"], worlds["fric"], worlds["sdf"], worlds["tbase"], worlds["wp"],
              worlds["food_init"], worlds["food_type"], worlds["type_vis"], worlds["type_val"],
              worlds["seeds"], T, stats)
    return stats


def trace_episode(params, spec, worlds, e, T):
    """Run one agent in world e with full recording for the viewer."""
    st = np.zeros(NSTAT, np.float32)
    tr_agent = np.zeros((T, TRACE_CH), np.float32)
    tr_food = np.zeros((T, NF_MAX, 3), np.float32)
    tr_x = np.zeros((T, D_IN), np.float32)
    tr_neu = np.zeros((T, NNEU_MAX), np.float32)
    run_episode(np.ascontiguousarray(params, np.float32), spec.arch_id, spec.dims, spec.off, spec.mask,
                worlds["hgt"][e], worlds["fric"][e], worlds["sdf"][e], worlds["tbase"][e],
                worlds["wp"][e], worlds["food_init"][e], worlds["food_type"][e],
                worlds["type_vis"][e], worlds["type_val"][e], worlds["seeds"][e], T,
                st, True, tr_agent, tr_food, tr_x, tr_neu)
    n = int(st[S_ALIVE])
    return dict(stats=st, agent=tr_agent[:n], food=tr_food[:n], x=tr_x[:n], neu=tr_neu[:n])


def fitness(stats, T):
    """Survival time + energy actually acquired (no hand-crafted reward)."""
    return stats[..., S_ALIVE] / T + 0.5 * stats[..., S_GAIN]
