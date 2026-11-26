"""Tests for embodied 15-param DNA organisms in the 2D shared world."""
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


def _ready_world(n_ready):
    """World with n_ready organisms that all satisfy the reproduction condition this tick."""
    from src.embodied import MIN_AGE
    w = EmbodiedWorld(seed=3, n_init=0)
    w.orgs = []
    for i in range(n_ready):
        org = build_organism(i, random_dna(seed=100 + i), x=8.0 + (i % 8) * 6.0, y=8.0 + (i // 8) * 6.0, hd=0.0)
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
