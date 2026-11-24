import numpy as np
import pytest

from pneuro.constants import NSTAT, S_ALIVE, WSIZE
from pneuro.models import ARCH_IDS, build_spec, init_params
from pneuro.sim import fitness, simulate, trace_episode
from pneuro.worlds import SCENARIOS, make_worlds

T = 120


@pytest.fixture(scope="module")
def worlds():
    return make_worlds(0, 3)


def test_worlds_are_valid():
    for s in SCENARIOS:
        w = make_worlds(1, 2, s)
        assert w["hgt"].dtype == np.float32 and w["sdf"].shape == w["tbase"].shape
        # border is solid, start position is in free space
        assert (w["sdf"][:, 0, :] < 0).all()
        for e in range(2):
            sx, sy = w["wp"][e, 11], w["wp"][e, 12]
            assert 0 < sx < WSIZE and 0 < sy < WSIZE


@pytest.mark.parametrize("arch", list(ARCH_IDS))
def test_param_layout_is_contiguous(arch):
    spec = build_spec(arch)
    ends = [o + int(np.prod(s)) for _, s, o in spec.parts]
    assert ends[-1] == spec.n_params
    assert all(spec.parts[i + 1][2] == ends[i] for i in range(len(ends) - 1))


@pytest.mark.parametrize("arch", list(ARCH_IDS))
def test_simulation_is_deterministic(arch, worlds):
    spec = build_spec(arch)
    P = np.stack([init_params(spec, np.random.default_rng(i)) for i in range(4)])
    a = simulate(P, spec, worlds, T)
    b = simulate(P, spec, worlds, T)
    assert a.shape == (4, 3, NSTAT)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(fitness(a, T)).all()


def test_trace_matches_batch(worlds):
    spec = build_spec("pyr_hebb")
    p = init_params(spec, np.random.default_rng(0))
    st = simulate(p[None], spec, worlds, T)[0, 1]
    tr = trace_episode(p, spec, worlds, 1, T)
    np.testing.assert_allclose(tr["stats"], st, rtol=1e-5)
    assert len(tr["agent"]) == int(st[S_ALIVE])


def test_mlp_hebbian_traces_change(worlds):
    spec = build_spec("mlp_hebb")
    p = init_params(spec, np.random.default_rng(3), 0.5)
    tr = trace_episode(p, spec, worlds, 0, T)
    H = spec.dims[2]
    hebb = tr["neu"][:, 2 * H:3 * H]
    assert hebb[0].sum() == 0 and hebb[-1].sum() > 0


def test_mlp_hebb_without_plasticity_equals_mlp(worlds):
    """alpha = 0 removes the plastic term, so mlp_hebb must reproduce mlp exactly."""
    a, b = build_spec("mlp"), build_spec("mlp_hebb")
    p = init_params(a, np.random.default_rng(5))
    q = np.concatenate([p, np.zeros(b.n_params - a.n_params, np.float32)])
    np.testing.assert_allclose(simulate(q[None], b, worlds, T), simulate(p[None], a, worlds, T), rtol=1e-5, atol=1e-6)


def test_reversed_start_probe():
    w = make_worlds(2, 4, "reversed_start")
    assert (w["type_val"][:, 0, 0] < 0).all() and (w["wp"][:, 7] < 0).all()


def test_hebbian_traces_change(worlds):
    spec = build_spec("pyr_hebb")
    p = init_params(spec, np.random.default_rng(3), 0.5)
    tr = trace_episode(p, spec, worlds, 0, T)
    N, B = spec.dims[3], spec.dims[4]
    hebb = tr["neu"][:, 2 * N * B // 2 + 4 * N: 2 * N * B // 2 + 4 * N + N * B]
    assert hebb[0].sum() == 0 and hebb[-1].sum() > 0
