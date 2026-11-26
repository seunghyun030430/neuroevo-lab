"""Unit tests for evaluation metrics, lesioning, and memoryless baseline invariants."""
import math

import numpy as np
import pytest

from pneuro.constants import NSTAT, S_ALIVE, S_NORD, S_NUT, S_TORD, S_TOX
from pneuro.evaluate import lesion, metrics
from pneuro.models import build_spec, init_params
from pneuro.sim import simulate
from pneuro.worlds import make_worlds


def test_learning_gain_is_zero_when_toxic_share_is_constant():
    st = np.zeros((4, NSTAT), dtype=np.float32)
    st[:, S_ALIVE] = 100
    # meals 1-3: 2 toxic, 2 nutritious (0.5); meals 7+: 4 toxic, 4 nutritious (0.5)
    st[:, S_TORD + 0] = 2
    st[:, S_NORD + 0] = 2
    st[:, S_TORD + 2] = 4
    st[:, S_NORD + 2] = 4
    st[:, S_TOX] = 6
    st[:, S_NUT] = 6
    m = metrics(st, T=100, n_params=1000)
    assert m["toxic_ratio"] == pytest.approx(0.5)
    assert m["learning_gain"] == pytest.approx(0.0)


def test_learning_gain_reflects_drop_in_late_toxic_share():
    st = np.zeros((2, NSTAT), dtype=np.float32)
    st[:, S_ALIVE] = 100
    # meals 1-3: 50% toxic; meals 7+: 10% toxic -> gain = 1 - 0.1/0.5 = 0.8
    st[:, S_TORD + 0] = 5
    st[:, S_NORD + 0] = 5
    st[:, S_TORD + 2] = 1
    st[:, S_NORD + 2] = 9
    st[:, S_TOX] = 6
    st[:, S_NUT] = 14
    m = metrics(st, T=100, n_params=1000)
    assert m["learning_gain"] == pytest.approx(0.8)


def test_metrics_handles_zero_meals_without_error():
    st = np.zeros((2, NSTAT), dtype=np.float32)
    st[:, S_ALIVE] = 50
    m = metrics(st, T=100, n_params=1000)
    assert math.isnan(m["toxic_ratio"])
    assert math.isnan(m["learning_gain"])


@pytest.mark.parametrize("arch", ["pyr_hebb", "mlp_hebb"])
def test_lesion_zeros_only_alpha(arch):
    spec = build_spec(arch)
    p = init_params(spec, np.random.default_rng(7), scale=0.5)
    q = lesion(spec, p)
    up, uq = spec.unpack(p), spec.unpack(q)
    assert np.all(uq["alpha"] == 0.0)
    for name, _, _ in spec.parts:
        if name != "alpha":
            np.testing.assert_array_equal(uq[name], up[name])


def test_memoryless_mlp_toxic_ratio_stays_near_chance():
    spec = build_spec("mlp")
    p = init_params(spec, np.random.default_rng(42), scale=0.3)
    w = make_worlds(123, 32, "train")
    st = simulate(p[None], spec, w, T=150)[0]
    m = metrics(st, T=150, n_params=spec.n_params)
    if not math.isnan(m["toxic_ratio"]):
        assert 0.30 <= m["toxic_ratio"] <= 0.70
