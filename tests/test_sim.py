"""Tests for the multi-agent endogenous natural selection ecosystem."""
import numpy as np

from src.constants import K_TYPES, MAX_AGE, MIN_AGE, N_MAX, STRAT_BLIND, STRAT_FIXED, STRAT_ORACLE
from src.oracle import run_sympatric
from src.sim import run_eco
from src.world import make_world, sample_spawns


def test_determinism():
    r1 = run_sympatric(seed=42, T=1000)
    r2 = run_sympatric(seed=42, T=1000)
    for a, b in zip(r1, r2):
        assert np.array_equal(a, b)


def test_no_reproduction_before_min_age():
    w = make_world(seed=7, T=MIN_AGE - 1)
    xs, ys, hds = sample_spawns(w["sdf"], 12, seed=107)
    init_strat = np.full(12, STRAT_ORACLE, dtype=np.int32)
    _, births, _, _, _ = run_eco(
        w["sdf"], w["food_pos"], w["food_type"], w["tables"], w["flip_period"],
        init_strat, xs, ys, hds, seed=207, T=MIN_AGE - 1, sample_every=50,
    )
    assert births.sum() == 0


def test_population_stays_within_carrying_capacity():
    pop, _, _, _, _ = run_sympatric(seed=3, T=3000, sample_every=100)
    assert int(pop.sum(axis=1).max()) <= N_MAX


def test_oracle_outperforms_controls_sympatric():
    pop, births, _, tord, nord = run_sympatric(seed=0, T=8000, sample_every=250)
    assert pop[-1, STRAT_ORACLE] > pop[-1, STRAT_BLIND]
    assert pop[-1, STRAT_ORACLE] > pop[-1, STRAT_FIXED]
    assert births[STRAT_ORACLE] > births[STRAT_BLIND]
    # Oracle late-meal toxic share should be well below chance (0.5)
    late_t = tord[STRAT_ORACLE, 2:].sum()
    late_n = nord[STRAT_ORACLE, 2:].sum()
    assert late_t + late_n > 20
    assert late_t / (late_t + late_n) < 0.25


def test_consecutive_tables_differ():
    w = make_world(seed=1, T=5000, flip_period=500)
    tabs = w["tables"]
    assert tabs.shape[1] == K_TYPES
    for i in range(1, len(tabs)):
        assert not np.array_equal(tabs[i] < 0, tabs[i - 1] < 0)
    assert MAX_AGE > MIN_AGE
