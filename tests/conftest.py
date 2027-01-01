import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]

from direct import Sphere  # noqa: E402

LMAX = 5


@pytest.fixture(scope="session")
def sphere():
    return Sphere(3 * LMAX)


@pytest.fixture()
def rng():
    return np.random.default_rng(20261229)


@pytest.fixture()
def sky(rng):
    """TT, EE, BB and TE are nonzero. TB and EB are 0."""
    out = {k: rng.uniform(1, 2, LMAX + 1) for k in ("TT", "EE", "BB")}
    return {**out, "TE": rng.uniform(-0.6, 0.6, LMAX + 1)}


@pytest.fixture()
def random_alm(rng):
    def make(spin, L=LMAX):
        a = np.zeros((L + 1, 2 * L + 1), complex)
        for l in range(abs(spin), L + 1):
            a[l, L - l:L + l + 1] = rng.normal(size=2 * l + 1) + 1j * rng.normal(size=2 * l + 1)
        return a

    return make
