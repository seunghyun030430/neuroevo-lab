"""Tests for the 15-parameter minimal 2D developmental recipe."""
import numpy as np

from src.genome import develop, mutate_genome, random_genome


def test_develop_is_deterministic():
    genome = random_genome(seed=12)
    r1 = develop(genome)
    r2 = develop(genome)
    assert genome.n_params == 15
    assert len(r1["cells"]) == len(r2["cells"])
    assert len(r1["edges"]) == len(r2["edges"])
    assert np.array_equal(r1["history"][-1][0], r2["history"][-1][0])


def test_bilateral_symmetry():
    genome = random_genome(seed=5)
    r = develop(genome, bilateral=True)
    alive_grid, state_grid = r["history"][-1]
    assert np.array_equal(alive_grid, alive_grid[:, ::-1])
    assert np.allclose(state_grid, state_grid[:, ::-1, :], atol=1e-5)


def test_edges_are_local_and_match_uv_product():
    r = develop(random_genome(seed=1))
    cells = r["cells"]
    for e in r["edges"]:
        a, b = cells[e["src"]], cells[e["dst"]]
        assert abs(a["x"] - b["x"]) + abs(a["y"] - b["y"]) == 1
        assert np.isclose(e["weight"], a["u"] * b["v"], atol=1e-5)


def test_mutation_preserves_size():
    d0 = random_genome(seed=3)
    d1 = mutate_genome(d0, seed=99)
    assert d1.n_params == d0.n_params == 15
    assert not np.array_equal(d0.W, d1.W)


def test_compiled_develop_matches_python_reference_exactly():
    from src.genome import _develop_reference, mutate_genome
    for s in range(200):
        genome = random_genome(seed=s)
        if s % 2:
            genome = mutate_genome(genome, seed=s + 1)
        for kw in (dict(grid_n=9, steps=6, bilateral=True, max_cells=20), dict(bilateral=False)):
            a, r = develop(genome, **kw), _develop_reference(genome, **kw)
            assert a["cells"] == r["cells"] and a["edges"] == r["edges"]
            for (al, st), (al_r, st_r) in zip(a["history"], r["history"]):
                assert np.array_equal(al, al_r) and np.array_equal(st, st_r)
