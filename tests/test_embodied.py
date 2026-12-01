"""Tests for embodied 15-param-genome organisms in the 2D shared world."""
import math

import numpy as np
import pytest

from src.genome import random_genome
from src.embodied import EmbodiedWorld, N_MAX, N_MIN, build_organism


def test_build_organism_has_valid_geometry_and_boundary():
    org = build_organism(0, random_genome(seed=4), x=10.0, y=10.0, hd=0.0)
    assert len(org.u) >= 1
    assert org.is_boundary.any()
    assert org.radius > 0.0
    assert org.W_net.shape == (len(org.u), len(org.u))


def test_embodied_world_runs_and_preserves_invariants():
    w = EmbodiedWorld(seed=7, n_init=20)
    for _ in range(300):
        w.step()
    assert N_MIN <= len(w.orgs) <= N_MAX
    for org in w.orgs:
        assert 0.0 <= org.energy <= 1.0 + 1e-6
        assert 0.0 < org.hp <= 1.0 + 1e-6
        assert np.all(np.isfinite(org.act))


def test_embodied_world_is_deterministic():
    w1 = EmbodiedWorld(seed=11, n_init=16)
    w2 = EmbodiedWorld(seed=11, n_init=16)
    for _ in range(100):
        w1.step()
        w2.step()
    assert len(w1.orgs) == len(w2.orgs)
    assert w1.total_births == w2.total_births
    assert w1.total_deaths == w2.total_deaths
    for a, b in zip(w1.orgs, w2.orgs):
        assert np.isclose(a.x, b.x) and np.isclose(a.y, b.y)


def _sense_food_reference(org, fx_a, fy_a, sense_r=9.0):
    """One-organism-at-a-time food sensing, as EmbodiedWorld.step computed it before batching."""
    n = len(org.u)
    ch, sh = math.cos(org.hd), math.sin(org.hd)
    ext = np.zeros(n, dtype=np.float32)
    dx_f = fx_a - org.x
    dy_f = fy_a - org.y
    near = np.flatnonzero(dx_f * dx_f + dy_f * dy_f < sense_r * sense_r)
    if len(near) > 0:
        n_dx, n_dy = dx_f[near], dy_f[near]
        bf_y = n_dx * ch + n_dy * sh
        bf_x = n_dx * sh - n_dy * ch
        for i in range(n):
            if not org.is_boundary[i]:
                continue
            vx = bf_x - org.rx[i]
            vy = bf_y - org.ry[i]
            dist = np.sqrt(vx * vx + vy * vy) + 1e-4
            if org.nx[i] == 0.0 and org.ny[i] == 0.0:
                align = np.ones_like(dist)
            else:
                align = (vx * org.nx[i] + vy * org.ny[i]) / dist
            sig = np.maximum(0.0, align) * np.maximum(0.0, 1.0 - dist / sense_r)
            ext[i] += float(sig.max()) * 1.4
    return ext, near


def test_compiled_food_sensing_matches_per_organism_reference():
    # The grid-bucketed compiled sensing must match the plain per-organism numpy form exactly.
    w = EmbodiedWorld(seed=5)
    for _ in range(200):
        w.step()
    alive = np.flatnonzero(w.falive)
    fx_a, fy_a = w.fx[alive], w.fy[alive]
    ext_all = w.sense_food()
    sensed = 0
    for k, org in enumerate(w.orgs):
        ext_ref, _ = _sense_food_reference(org, fx_a, fy_a)
        assert np.array_equal(ext_all[k, :len(org.u)], ext_ref)
        sensed += int((ext_ref > 0).any())
    assert sensed > 0  # the comparison actually exercised nonzero signals


def _act_and_move_reference(org, ext):
    """One organism's nerve net, propulsion and metabolism in plain numpy."""
    from src.embodied import SENSE_CROSS, WORLD_SIZE
    ext = ext.copy()
    wall_d = min(org.x, WORLD_SIZE - org.x, org.y, WORLD_SIZE - org.y)
    if wall_d < 4.0:
        ext[org.is_boundary] -= (1.0 - wall_d / 4.0) * 0.6
    if SENSE_CROSS:
        ext = ext[org.mirror]  # boundary input drives the mirror-image cell
    ext += (0.5 - org.energy) * 0.25
    act = np.tanh(org.W_net @ org.act + ext).astype(np.float32)
    forces = 0.5 * (act + 1.0)
    mass = max(float(len(act)), 1.0)
    thrust = float(forces.sum()) / (mass ** 0.78) * 0.18
    torque = max(-0.3, min(0.3, float((org.rx * forces).sum()) / (mass ** 0.9) * 0.55))
    hd = (org.hd + torque + math.pi) % (2.0 * math.pi) - math.pi
    margin = org.radius + 0.5
    x = min(max(org.x + math.cos(hd) * thrust, margin), WORLD_SIZE - margin)
    y = min(max(org.y + math.sin(hd) * thrust, margin), WORLD_SIZE - margin)
    cost = 0.0007 + 0.00009 * len(act) + 0.0012 * thrust * thrust
    return act, hd, x, y, org.energy - cost


def test_compiled_tick_matches_numpy_reference_for_one_tick():
    from src.embodied import REPRO_CD
    w = EmbodiedWorld(seed=9)
    for _ in range(300):
        w.step()
    w.falive[:] = False  # no eating, so each organism's tick is independent of the others
    ext_all = w.sense_food()
    expected = {o.oid: _act_and_move_reference(o, ext_all[k, :len(o.u)]) for k, o in enumerate(w.orgs)}
    w.step()
    checked = 0
    for o in w.orgs:
        if o.oid not in expected or o.energy <= 0.0 or o.repro_cd == REPRO_CD:
            continue
        act, hd, x, y, energy = expected[o.oid]
        assert np.allclose(o.act, act, atol=1e-5)
        assert math.isclose(o.hd, hd, abs_tol=1e-4)
        assert math.isclose(o.x, x, abs_tol=1e-4) and math.isclose(o.y, y, abs_tol=1e-4)
        assert math.isclose(o.energy, energy, abs_tol=1e-6)
        checked += 1
    assert checked > 100


def test_organism_fields_survive_world_entry_and_exit():
    org = build_organism(0, random_genome(seed=8), x=30.0, y=40.0, hd=0.5)
    org.energy, org.age = 0.9, 77
    w = EmbodiedWorld(seed=1, n_init=0)
    w.orgs = [org]
    w.step()
    assert org._w is w and org.age == 78
    org.energy = 0.0
    org.hp = 0.005  # starves this tick
    w.step()
    assert org not in w.orgs and org._w is None
    assert org.hp <= 0.0 and org.age == 79 and len(org.act) == len(org.u)


def _ready_world(n_ready):
    """World with n_ready organisms that all satisfy the reproduction condition this tick."""
    from src.embodied import MIN_AGE
    w = EmbodiedWorld(seed=3, n_init=0)
    w.orgs = []
    for i in range(n_ready):
        # 24 per row at 7.5 spacing keeps even N_MAX organisms inside the world
        org = build_organism(i, random_genome(seed=100 + i), x=8.0 + (i % 24) * 7.5, y=8.0 + (i // 24) * 7.5, hd=0.0)
        org.age, org.energy, org.repro_cd = MIN_AGE + 10, 1.0, 0
        w.orgs.append(org)
    w.next_oid = n_ready
    return w


def test_population_cap_holds_when_every_parent_is_ready():
    # Regression: the cap used to count only already-processed organisms, so a full world of
    # ready parents could grow to 1.5 x N_MAX in one tick.
    w = _ready_world(N_MAX)
    w.step()
    assert len(w.orgs) <= N_MAX
    assert w.total_births == 0

    w = _ready_world(N_MAX - 8)
    w.step()
    assert len(w.orgs) == N_MAX
    assert w.total_births == 8


def test_old_age_death_at_max_age():
    from src.embodied import MAX_AGE, MIN_AGE
    for age, survives in ((MAX_AGE - 50, True), (MAX_AGE + 50, False)):
        w = EmbodiedWorld(seed=3, n_init=0)
        org = build_organism(0, random_genome(seed=100), x=50.0, y=50.0, hd=0.0)
        org.age, org.energy, org.repro_cd = max(age, MIN_AGE + 10), 1.0, 0
        w.orgs = [org]
        w.next_oid = 1
        w.step()
        assert (org in w.orgs) == survives, age


def test_sense_gain_zero_removes_food_signal(monkeypatch):
    import src.embodied as E
    w = EmbodiedWorld(seed=9)
    for _ in range(300):
        w.step()
    assert (w.sense_food() > 0).any()  # food is in range, so the cut is actually exercised
    monkeypatch.setattr(E, "SENSE_GAIN", 0.0)
    expected = {o.oid: _act_and_move_reference(o, np.zeros(len(o.u), np.float32)) for o in w.orgs}
    w.step()
    checked = 0
    for o in w.orgs:
        if o.oid not in expected:
            continue
        act, hd, x, y, _ = expected[o.oid]
        assert np.allclose(o.act, act, atol=1e-5)
        assert math.isclose(o.x, x, abs_tol=1e-4) and math.isclose(o.y, y, abs_tol=1e-4)
        checked += 1
    assert checked > 100


def test_patchy_food_clusters_around_moving_centres(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "FOOD_PATCHES", 4)
    monkeypatch.setattr(E, "FOOD_PATCH_LIFE", 50)
    w = EmbodiedWorld(seed=2, n_init=0)

    def near_share():
        d = np.hypot(w.fx[:, None] - w.px[None, :], w.fy[:, None] - w.py[None, :]).min(axis=1)
        return float((d < 4 * E.FOOD_PATCH_SD).mean())

    assert near_share() > 0.99  # every food item starts inside some patch cloud
    centres = (w.px.copy(), w.py.copy())
    for _ in range(60):
        w.step()
    assert not np.allclose(w.px, centres[0])  # every centre has jumped at least once
    w.falive[:] = False
    w.ftimer[:] = 1
    w.step()  # all food regrows around the current centres
    assert near_share() > 0.99


def test_lone_cell_is_a_boundary_cell_that_senses_all_around():
    # Regression: a one-cell body had a zero outward normal, so it was not a boundary cell,
    # received no food signal and skipped the eating condition.
    org = None
    for seed in range(2000):
        cand = build_organism(0, random_genome(seed=seed), x=50.0, y=50.0, hd=0.0)
        if len(cand.u) == 1:
            org = cand
            break
    assert org is not None
    assert org.is_boundary[0] and org.nx[0] == 0.0 and org.ny[0] == 0.0
    w = EmbodiedWorld(seed=3, n_init=0)
    w.orgs = [org]
    w.falive[:] = False
    for dx, dy in ((3.0, 0.0), (-3.0, 0.0), (0.0, -3.0)):  # ahead-right, behind-left, any side
        w.fx[0], w.fy[0], w.falive[0] = 50.0 + dx, 50.0 + dy, True
        ext = w.sense_food()
        assert ext[0, 0] > 0.0


def test_mirror_maps_each_cell_across_the_midline():
    for seed in range(40):
        org = build_organism(0, random_genome(seed=seed), x=50.0, y=50.0, hd=0.0)
        m = org.mirror
        assert np.array_equal(m[m], np.arange(len(m)))  # an involution
        paired = m != np.arange(len(m))
        # paired cells sit on the same row, mirrored about one vertical axis (constant x sum)
        assert np.allclose(org.ry[paired], org.ry[m[paired]])
        sums = org.rx[paired] + org.rx[m[paired]]
        assert np.allclose(sums, sums[0]) if paired.any() else True


def test_crossed_wiring_turns_toward_food_on_the_left():
    # Food ahead-left of a symmetric resting organism must turn it counter-clockwise (toward it).
    import src.embodied as E
    w = E.EmbodiedWorld(seed=3, n_init=0)
    org = None
    for seed in range(500):
        cand = build_organism(0, random_genome(seed=seed), x=96.0, y=96.0, hd=0.0, energy=0.5)
        if len(cand.u) >= 6 and np.all(cand.mirror[cand.rx < -1e-6] != np.flatnonzero(cand.rx < -1e-6)):
            org = cand
            break
    assert org is not None
    w.orgs = [org]
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    w.fx[0], w.fy[0], w.falive[0] = 96.0 + 3.0, 96.0 + 3.0, True  # 45 degrees to the left
    w.step()
    assert org.hd > 0.0


def _body_of_size(lo, hi, start=0):
    for seed in range(start, start + 3000):
        org = build_organism(0, random_genome(seed=seed), x=0.0, y=0.0, hd=0.0, energy=0.5)
        if lo <= len(org.u) <= hi:
            return seed
    raise AssertionError("no body in range")


def test_food_split_puts_uniform_food_left_and_patches_right(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "FOOD_PATCHES", 4)
    monkeypatch.setattr(E, "FOOD_SPLIT", 1)
    monkeypatch.setattr(E, "FOOD_PATCH_LIFE", 50)
    w = EmbodiedWorld(seed=2, n_init=0)
    half = E.WORLD_SIZE / 2
    for _ in range(2):
        first = np.arange(E.N_FOOD) < E.N_FOOD // 2
        assert (w.fx[first] < half).all() and (w.fx[~first] >= half).all()
        assert (w.px > half).all()
        d = np.hypot(w.fx[~first, None] - w.px[None, :], w.fy[~first, None] - w.py[None, :]).min(axis=1)
        assert (d < 4 * E.FOOD_PATCH_SD).mean() > 0.99
        for _ in range(60):
            w.step()  # centres jump, still in the right half
        w.falive[:] = False
        w.ftimer[:] = 1
        w.step()  # everything regrows


def test_food_split_needs_patches(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "FOOD_SPLIT", 1)
    with pytest.raises(ValueError):
        EmbodiedWorld(seed=0, n_init=0)


def test_contact_pushes_overlapping_bodies_apart_lighter_moves_more(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "CONTACT", 1)
    big = build_organism(0, random_genome(seed=_body_of_size(30, 60)), x=96.0, y=96.0, hd=0.0, energy=0.5)
    small = build_organism(1, random_genome(seed=_body_of_size(4, 10)), x=96.3, y=96.0, hd=0.0, energy=0.5)
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    w.orgs = [big, small]
    w.next_oid = 2
    w.step()
    d = math.hypot(big.x - small.x, big.y - small.y)
    assert d >= big.radius + small.radius - 1e-6
    # without contact the same pair stays overlapped
    monkeypatch.setattr(E, "CONTACT", 0)
    big2 = build_organism(0, big.genome, x=96.0, y=96.0, hd=0.0, energy=0.5)
    small2 = build_organism(1, small.genome, x=96.3, y=96.0, hd=0.0, energy=0.5)
    w2 = EmbodiedWorld(seed=3, n_init=0)
    w2.falive[:] = False
    w2.ftimer[:] = 10 ** 9
    w2.orgs = [big2, small2]
    w2.step()
    assert math.hypot(big2.x - small2.x, big2.y - small2.y) < big2.radius + small2.radius
    # the lighter body took most of the displacement
    assert math.hypot(small.x - small2.x, small.y - small2.y) > math.hypot(big.x - big2.x, big.y - big2.y)


def test_predation_kills_touching_smaller_prey_and_feeds_the_predator(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "PREDATION", 1)
    pred_seed, prey_seed = _body_of_size(30, 60), _body_of_size(4, 10)
    for prey_x, killed in ((96.3, True), (130.0, False)):
        pred = build_organism(0, random_genome(seed=pred_seed), x=96.0, y=96.0, hd=0.0, energy=0.5)
        prey = build_organism(1, random_genome(seed=prey_seed), x=prey_x, y=96.0, hd=0.0, energy=0.5)
        w = EmbodiedWorld(seed=3, n_init=0)
        w.falive[:] = False
        w.ftimer[:] = 10 ** 9
        w.orgs = [pred, prey]
        w.next_oid = 2
        e0 = pred.energy
        w.step()
        if not pred.act[pred.is_boundary].max() > -0.1:
            continue  # mouth closed this tick: nothing to check
        assert (prey not in w.orgs) == killed
        if killed:
            assert prey.cause == "predation" and pred.n_kills == 1 and w.total_kills == 1
            assert pred.energy > e0  # gained more than the tick's metabolic cost
        else:
            assert pred.n_kills == 0


def test_no_predation_between_similar_sizes(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "PREDATION", 1)
    seed = _body_of_size(20, 40)
    a = build_organism(0, random_genome(seed=seed), x=96.0, y=96.0, hd=0.0, energy=0.5)
    b = build_organism(1, random_genome(seed=seed), x=96.2, y=96.0, hd=math.pi, energy=0.5)
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    w.orgs = [a, b]
    w.step()
    assert a in w.orgs and b in w.orgs and w.total_kills == 0


def test_organism_signal_sign_follows_relative_size_and_cell_u():
    small = build_organism(0, random_genome(seed=_body_of_size(4, 10)), x=96.0, y=96.0, hd=0.0)
    big = build_organism(1, random_genome(seed=_body_of_size(30, 60)), x=96.0 + 3.0, y=96.0 + 3.0, hd=0.0)
    w = EmbodiedWorld(seed=3, n_init=0)
    w.orgs = [small, big]
    ext = w.sense_orgs()
    n_s, n_b = len(small.u), len(big.u)
    s_row, b_row = ext[0, :n_s], ext[1, :n_b]
    # the small one sees a larger neighbour: signal sign = sign(u); the big one sees the opposite
    seen_s = s_row != 0
    seen_b = b_row != 0
    assert seen_s.any() and seen_b.any()
    assert np.all(np.sign(s_row[seen_s]) == np.sign(small.u[seen_s]))
    assert np.all(np.sign(b_row[seen_b]) == -np.sign(big.u[seen_b]))
    assert not ext[0, ~small.is_boundary].any() if (~small.is_boundary).any() else True


@pytest.mark.parametrize("fix", [-1.0, 1.0])
def test_hormone_scales_cell_gain_by_u_and_accumulates_secretion(monkeypatch, fix):
    import src.embodied as E
    monkeypatch.setattr(E, "HORMONE_GAIN", 0.5)
    monkeypatch.setattr(E, "HORMONE_FIX", fix)
    org = build_organism(0, random_genome(seed=_body_of_size(15, 40)), x=96.0, y=96.0, hd=0.0, energy=0.3)
    rng = np.random.default_rng(0)
    a0 = rng.uniform(-0.8, 0.8, len(org.u)).astype(np.float32)
    org.act = a0
    org.hormone = 2.0
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False   # no food signal, far from walls: the only input is the hunger cue
    w.ftimer[:] = 10 ** 9
    w.orgs = [org]
    w.step()
    h_mod = 2.0 if fix < 0 else fix
    gain = np.maximum(0.0, 1.0 + 0.5 * org.u.astype(np.float64) * h_mod).astype(np.float32)
    hunger = np.float32((0.5 - 0.3) * 0.25)
    act = np.tanh(gain * (org.W_net @ a0 + hunger))
    assert np.allclose(org.act, act, atol=1e-5)
    sec = np.mean(np.maximum(0.0, org.v) * 0.5 * (act + 1.0))
    assert math.isclose(org.hormone, 0.9 * 2.0 + sec, rel_tol=1e-5)


def test_hormone_off_leaves_level_at_zero():
    w = EmbodiedWorld(seed=5, n_init=30)
    for _ in range(50):
        w.step()
    assert all(o.hormone == 0.0 for o in w.orgs)


@pytest.mark.parametrize("src,state_fix,food", [(1, -1.0, False), (1, 0.7, False), (2, -1.0, False),
                                                (2, -1.0, True), (2, 3.0, False)])
def test_state_hormone_secretes_from_gland_by_hunger_or_meal(monkeypatch, src, state_fix, food):
    import src.embodied as E
    monkeypatch.setattr(E, "HORMONE_GAIN", 0.5)
    monkeypatch.setattr(E, "HORMONE_SRC", src)
    monkeypatch.setattr(E, "HORMONE_STATE_FIX", state_fix)
    org = build_organism(0, random_genome(seed=_body_of_size(15, 40)), x=96.0, y=96.0, hd=0.0, energy=0.3)
    org.hormone = 2.0
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    if food:   # one food item under the body centre
        w.fx[0], w.fy[0], w.falive[0] = 96.0, 96.0, True
    w.orgs = [org]
    w.step()
    gland = float(np.mean(np.maximum(0.0, org.v)))
    if state_fix >= 0:
        state = state_fix
    elif src == 1:
        state = 1.0 - org.energy
    else:
        state = (1.0 / E.HORMONE_DECAY) if org.eaten else 0.0
    assert (org.eaten == 1) == food
    assert math.isclose(org.hormone, 0.9 * 2.0 + gland * state, rel_tol=1e-5)


def test_yoked_hormone_uses_partner_state(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "HORMONE_GAIN", 0.5)
    monkeypatch.setattr(E, "HORMONE_SRC", 1)
    g = random_genome(seed=_body_of_size(15, 40))
    a = build_organism(0, g, x=60.0, y=60.0, hd=0.0, energy=0.9)
    b = build_organism(1, g, x=130.0, y=130.0, hd=0.0, energy=0.2)
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    w.orgs = [a, b]
    w.step()                                  # binds slots; both use their own state
    gland = float(np.mean(np.maximum(0.0, a.v)))
    assert math.isclose(a.hormone, gland * (1.0 - a.energy), rel_tol=1e-5)
    w._yoke[a._slot] = b._slot                # a now follows b's hunger (b is processed after a)
    h0, b_state = a.hormone, b.hstate
    w.step()
    assert math.isclose(b_state, 1.0 - b.energy, abs_tol=0.01)
    assert math.isclose(a.hormone, 0.9 * h0 + gland * b_state, rel_tol=1e-5)


def _two_body_world(pred_seed, prey_seed, prey_dx):
    pred = build_organism(0, random_genome(seed=pred_seed), x=96.0, y=96.0, hd=0.0, energy=0.5)
    prey = build_organism(1, random_genome(seed=prey_seed), x=96.0 + prey_dx, y=96.0, hd=0.0, energy=0.5)
    w = EmbodiedWorld(seed=3, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9
    w.orgs = [pred, prey]
    w.next_oid = 2
    return w, pred, prey


@pytest.mark.parametrize("width,opt,killed", [(100.0, 0.35, True), (0.01, 0.35, False), (0.01, None, True)])
def test_predation_kernel_kills_by_size_ratio(monkeypatch, width, opt, killed):
    """Kernel rule: a flat kernel (wide) always kills a touching body; a sharp kernel kills only at
    the optimal ratio (opt None: set to the actual prey / predator ratio)."""
    import src.embodied as E
    monkeypatch.setattr(E, "PREDATION", 2)
    monkeypatch.setattr(E, "PRED_WIDTH", width)
    pred_seed, prey_seed = _body_of_size(30, 60), _body_of_size(4, 10)
    w, pred, prey = _two_body_world(pred_seed, prey_seed, 0.3)
    monkeypatch.setattr(E, "PRED_OPT", len(prey.u) / len(pred.u) if opt is None else opt)
    w.step()
    if not pred.act[pred.is_boundary].max() > -0.1:
        pytest.skip("mouth closed this tick")
    assert (prey not in w.orgs) == killed


def test_handling_time_shuts_the_mouth_after_a_kill(monkeypatch):
    import src.embodied as E
    monkeypatch.setattr(E, "PREDATION", 1)
    monkeypatch.setattr(E, "PRED_HANDLE", 5)
    w, pred, prey = _two_body_world(_body_of_size(30, 60), _body_of_size(4, 10), 0.3)
    w.step()
    if prey in w.orgs:
        pytest.skip("mouth closed this tick")
    assert pred.handle == 5
    w.fx[0], w.fy[0], w.falive[0] = pred.x, pred.y, True      # food right under the predator
    for _ in range(3):
        w.fx[0], w.fy[0] = pred.x, pred.y
        w.step()
    assert pred.eaten == 0 and w.falive[0] and pred.handle == 2


def test_diet_tradeoff_scales_food_energy(monkeypatch):
    import src.embodied as E
    gains = {}
    for q in (0.0, 2.0):
        monkeypatch.setattr(E, "DIET_Q", q)
        for seed in range(50):
            org = build_organism(0, random_genome(seed=seed), x=96.0, y=96.0, hd=0.0, energy=0.5)
            w = EmbodiedWorld(seed=3, n_init=0)
            w.falive[:] = False
            w.ftimer[:] = 10 ** 9
            w.fx[0], w.fy[0], w.falive[0] = 96.0, 96.0, True
            w.orgs = [org]
            w.next_oid = 1
            w.step()
            if org.eaten:
                gains.setdefault(seed, {})[q] = org.energy
                break
    seed = next(s for s, g in gains.items() if len(g) == 2)
    c = 1.0 / (1.0 + math.exp(-random_genome(seed=seed).diet))
    # q = 2 keeps (1 - c)^2 of the food's 0.22
    assert gains[seed][0.0] - gains[seed][2.0] == pytest.approx(0.22 * (1.0 - (1.0 - c) ** 2), abs=1e-6)


def test_diet_mutates_without_changing_the_developmental_genes():
    from src.genome import Genome, mutate_genome
    g = random_genome(seed=4)
    shifted = Genome(W=g.W.copy(), b=g.b.copy(), sigma=g.sigma, diet=g.diet + 1.3)
    changed = 0
    for s in range(200):
        a, b = mutate_genome(g, seed=s), mutate_genome(shifted, seed=s)
        assert np.array_equal(a.W, b.W) and np.array_equal(a.b, b.b) and a.sigma == b.sigma
        assert b.diet - shifted.diet == pytest.approx(a.diet - g.diet)
        changed += a.diet != g.diet
    assert 40 < changed < 110     # p_mut 0.35 of 200
