"""Tests for the 15-parameter minimal 2D developmental recipe."""
import numpy as np

from src.dev import develop, mutate_dna, random_dna


def test_develop_is_deterministic():
    dna = random_dna(seed=12)
    r1 = develop(dna)
    r2 = develop(dna)
    assert dna.n_params == 15
    assert len(r1["cells"]) == len(r2["cells"])
    assert len(r1["edges"]) == len(r2["edges"])
    assert np.array_equal(r1["history"][-1][0], r2["history"][-1][0])


def test_bilateral_symmetry():
    dna = random_dna(seed=5)
    r = develop(dna, bilateral=True)
    alive_grid, state_grid = r["history"][-1]
    assert np.array_equal(alive_grid, alive_grid[:, ::-1])
    assert np.allclose(state_grid, state_grid[:, ::-1, :], atol=1e-5)


def test_edges_are_local_and_match_uv_product():
    r = develop(random_dna(seed=1))
    cells = r["cells"]
    for e in r["edges"]:
        a, b = cells[e["src"]], cells[e["dst"]]
        assert abs(a["x"] - b["x"]) + abs(a["y"] - b["y"]) == 1
        assert np.isclose(e["weight"], a["u"] * b["v"], atol=1e-5)


def test_mutation_preserves_size():
    d0 = random_dna(seed=3)
    d1 = mutate_dna(d0, seed=99)
    assert d1.n_params == d0.n_params == 15
    assert not np.array_equal(d0.W, d1.W)
