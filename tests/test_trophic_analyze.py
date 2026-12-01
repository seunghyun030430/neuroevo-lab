import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trophic_analyze import split2  # noqa: E402

_r = np.random.default_rng(0)


@pytest.mark.parametrize("x,split", [
    (_r.normal(0, 1, 300), False),                                       # unimodal
    (_r.uniform(0, 1, 300), False),                                      # flat
    (_r.exponential(1, 300), False),                                     # skewed
    (np.r_[_r.normal(0, 1, 200), _r.normal(2, 1, 200)], False),          # overlapping peaks
    (np.r_[_r.normal(0, 0.3, 200), _r.normal(3, 0.3, 100)], True),       # two peaks
    (np.r_[_r.normal(0, 0.3, 270), _r.normal(3, 0.3, 30)], True),        # minority peak at 10%
    (np.r_[_r.normal(0, 0.3, 290), _r.normal(3, 0.3, 10)], False),       # below the 10% share
])
def test_split2_needs_two_separated_peaks(x, split):
    assert (split2(x) is not None) == split
