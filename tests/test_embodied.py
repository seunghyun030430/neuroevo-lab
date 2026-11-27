"""Tests for embodied 15-param DNA organisms in the 2D shared world."""
import math

import numpy as np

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


def test_batched_food_sensing_matches_per_organism_reference():
    # Batched sensing must stay bit-identical to the per-organism form, so runs stay comparable.
    w = EmbodiedWorld(seed=5)
    for _ in range(200):
        w.step()
    alive = np.flatnonzero(w.falive)
    fx_a, fy_a = w.fx[alive], w.fy[alive]
    ext_all, near_food, near_lo, near_hi = w._sense_food(fx_a, fy_a, 9.0)
    sensed = 0
    for k, org in enumerate(w.orgs):
        ext_ref, near_ref = _sense_food_reference(org, fx_a, fy_a)
        assert np.array_equal(ext_all[k, :len(org.u)], ext_ref)
        assert np.array_equal(near_food[near_lo[k]:near_hi[k]], near_ref)
        sensed += int((ext_ref > 0).any())
    assert sensed > 0  # the comparison actually exercised nonzero signals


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

