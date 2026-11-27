"""Tests for embodied 15-param DNA organisms in the 2D shared world."""
import math

import numpy as np
import pytest

from src.dev import random_dna
from src.embodied import EmbodiedWorld, N_MAX, N_MIN, build_organism


def test_build_organism_has_valid_geometry_and_boundary():
    org = build_organism(0, random_dna(seed=4), x=10.0, y=10.0, hd=0.0)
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


def _act_and_move_reference(org, ext, damage_mode=False):
    """One organism's nerve net, propulsion, metabolism and damage in plain numpy."""
    from src.embodied import DMG_COST, DMG_THRUST, REPAIR_COST, WORLD_SIZE, damage_step, repair_rate
    ext = ext.copy()
    wall_d = min(org.x, WORLD_SIZE - org.x, org.y, WORLD_SIZE - org.y)
    if wall_d < 4.0:
        ext[org.is_boundary] -= (1.0 - wall_d / 4.0) * 0.6
    ext += (0.5 - org.energy) * 0.25
    act = np.tanh(org.W_net @ org.act + ext).astype(np.float32)
    forces = 0.5 * (act + 1.0)
    mass = max(float(len(act)), 1.0)
    thrust = float(forces.sum()) / (mass ** 0.78) * 0.18
    if damage_mode:
        thrust *= 1.0 - DMG_THRUST * org.damage
    torque = max(-0.3, min(0.3, float((org.rx * forces).sum()) / (mass ** 0.9) * 0.55))
    hd = (org.hd + torque + math.pi) % (2.0 * math.pi) - math.pi
    margin = org.radius + 0.5
    x = min(max(org.x + math.cos(hd) * thrust, margin), WORLD_SIZE - margin)
    y = min(max(org.y + math.sin(hd) * thrust, margin), WORLD_SIZE - margin)
    cost = 0.0007 + 0.00009 * len(act) + 0.0012 * thrust * thrust
    damage = org.damage
    if damage_mode:
        r = repair_rate(org.dna)
        cost = cost * (1.0 + DMG_COST * damage) + REPAIR_COST * r
        damage = damage_step(damage, thrust, r)
    return act, hd, x, y, org.energy - cost, damage


@pytest.mark.parametrize("aging", ["cutoff", "damage"])
def test_compiled_tick_matches_numpy_reference_for_one_tick(aging):
    from src.embodied import REPRO_CD
    w = EmbodiedWorld(seed=9, aging=aging)
    for _ in range(300):
        w.step()
    w.falive[:] = False  # no eating, so each organism's tick is independent of the others
    ext_all = w.sense_food()
    expected = {o.oid: _act_and_move_reference(o, ext_all[k, :len(o.u)], aging == "damage")
                for k, o in enumerate(w.orgs)}
    w.step()
    checked = 0
    for o in w.orgs:
        if o.oid not in expected or o.energy <= 0.0 or o.repro_cd == REPRO_CD:
            continue
        act, hd, x, y, energy, damage = expected[o.oid]
        assert np.allclose(o.act, act, atol=1e-5)
        assert math.isclose(o.hd, hd, abs_tol=1e-4)
        assert math.isclose(o.x, x, abs_tol=1e-4) and math.isclose(o.y, y, abs_tol=1e-4)
        assert math.isclose(o.energy, energy, abs_tol=1e-6)
        assert math.isclose(o.damage, damage, abs_tol=1e-6)
        checked += 1
    assert checked > 100


def test_organism_fields_survive_world_entry_and_exit():
    org = build_organism(0, random_dna(seed=8), x=30.0, y=40.0, hd=0.5)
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
        org = build_organism(i, random_dna(seed=100 + i), x=8.0 + (i % 24) * 7.5, y=8.0 + (i // 24) * 7.5, hd=0.0)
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


def test_unknown_aging_mode_is_rejected():
    with pytest.raises(ValueError):
        EmbodiedWorld(seed=0, n_init=0, aging="immortal")


def test_damage_settles_under_low_input_and_runs_away_under_high_input():
    from src.embodied import REPAIR_MAX, damage_step
    r = REPAIR_MAX / 2
    d_slow, d_fast = 0.0, 0.0
    for _ in range(20000):
        d_slow = damage_step(d_slow, thrust=0.1, r=r)   # input below r / 4: stable equilibrium
        d_fast = damage_step(d_fast, thrust=0.35, r=r)  # input above r / 4: runaway
    assert d_slow < 0.3
    assert damage_step(d_slow, 0.1, r) == pytest.approx(d_slow, abs=1e-9)
    assert d_fast == 1.0


def _one_ready_parent(aging, age):
    from src.embodied import MIN_AGE
    w = EmbodiedWorld(seed=3, n_init=0, aging=aging)
    org = build_organism(0, random_dna(seed=100), x=50.0, y=50.0, hd=0.0)
    org.age, org.energy, org.repro_cd = max(age, MIN_AGE + 10), 1.0, 0
    w.orgs = [org]
    w.next_oid = 1
    return w, org


def test_old_age_death_only_in_cutoff_mode():
    from src.embodied import MAX_AGE
    for aging, survives in (("cutoff", False), ("none", True), ("damage", True)):
        w, org = _one_ready_parent(aging, MAX_AGE + 50)
        w.step()
        assert (org in w.orgs) == survives, aging


def test_birth_splits_parent_damage_by_inherited_share():
    from src.embodied import damage_share
    w, parent = _one_ready_parent("damage", 300)
    parent.damage = 0.4
    w.step()
    child = next(o for o in w.orgs if o.oid != parent.oid and o.gen == 1)
    q = damage_share(parent.dna)
    # Split happens after this tick's damage update, so compare the pre-split total
    total = parent.damage + child.damage
    assert np.isclose(child.damage, q * total)
    assert np.isclose(parent.damage, (1.0 - q) * total)


def test_life_history_genes_leave_developmental_genes_unchanged():
    # lh is drawn and mutated after W, b and sigma, so existing seeds keep their bodies
    from src.dev import mutate_dna
    rng = np.random.default_rng(12)
    W = (rng.standard_normal((3, 4)) * 1.1).astype(np.float32)
    b = (rng.standard_normal(3) * 0.4).astype(np.float32)
    d = random_dna(seed=12)
    assert np.array_equal(d.W, W) and np.array_equal(d.b, b)
    assert d.lh.shape == (2,)
    child = mutate_dna(d, seed=5)
    rng = np.random.default_rng(5)
    sigma = float(np.clip(d.sigma * np.exp(0.2 * rng.standard_normal()), 0.02, 0.8))
    mask = rng.random(d.W.shape) < 0.35
    noise = rng.standard_normal(d.W.shape).astype(np.float32) * sigma
    assert child.sigma == sigma
    assert np.array_equal(child.W, (d.W + mask * noise).astype(np.float32))


def test_inert_life_history_pins_damage_share_at_half():
    w, parent = _one_ready_parent("damage", 300)
    w.lh_inert = True
    parent.dna.lh[1] = 4.0  # would pass ~98% of damage if the gene were active
    parent.damage = 0.4
    w.step()
    child = next(o for o in w.orgs if o.oid != parent.oid)
    assert np.isclose(child.damage, parent.damage)


def test_frozen_life_history_genes_copy_to_child_and_keep_body():
    w, parent = _one_ready_parent("damage", 300)
    w.lh_frozen = True
    parent.dna.lh[:] = (1.7, -2.3)
    ref, ref_parent = _one_ready_parent("damage", 300)
    ref_parent.dna.lh[:] = (1.7, -2.3)
    w.step()
    ref.step()
    child = next(o for o in w.orgs if o.oid != parent.oid)
    ref_child = next(o for o in ref.orgs if o.oid != ref_parent.oid)
    assert np.array_equal(child.dna.lh, parent.dna.lh)
    assert child.dna.lh is not parent.dna.lh
    assert not np.array_equal(ref_child.dna.lh, ref_parent.dna.lh)
    assert np.array_equal(child.dna.W, ref_child.dna.W)


def test_shuffle_permutes_life_history_genes_only_on_interval():
    w = EmbodiedWorld(seed=4, n_init=40, aging="damage", lh_shuffle=3)
    for _ in range(2):
        w.step()
    body = {o.oid: o.dna.W.copy() for o in w.orgs}
    genes = {o.oid: o.dna.lh.copy() for o in w.orgs}
    w.step()  # tick 3: shuffle
    kept = [o for o in w.orgs if o.oid in genes]
    assert all(np.array_equal(o.dna.W, body[o.oid]) for o in kept)
    assert any(not np.array_equal(o.dna.lh, genes[o.oid]) for o in kept)
    pool = sorted(map(tuple, (o.dna.lh for o in w.orgs)))
    assert len({id(o.dna.lh) for o in w.orgs}) == len(w.orgs)
    assert set(map(tuple, (g for oid, g in genes.items() if oid in {o.oid for o in kept}))) <= set(pool)


def test_damage_scale_multiplies_input():
    from src.embodied import damage_step
    assert np.isclose(damage_step(0.0, 0.2, 0.0, scale=3.0), 3.0 * damage_step(0.0, 0.2, 0.0))
