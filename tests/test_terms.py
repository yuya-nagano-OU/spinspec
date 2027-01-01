"""`PowerSpectrum.terms`: values computed only from what its documentation says, against `evaluate`."""

import numpy as np
import pytest
import sympy as sp

from spinspec import conj, eb_spectra, eth, power_spectrum
from spinspec.numeric import conjugate_alm, wigner3j
from spinspec.terms import ell
from test_compact import CASES, LMAX, VALUES, P, T, U, V, b, by_hand, h, random_scan
from test_cross import ALL, CASES as CROSS, build
from test_mask import FULL, W, pair


def product_alm(factors, sphere, grid):
    """Coefficients of a product of scan fields, using only f.name, f.conj and f.spin of the documentation."""
    top = 2 * LMAX
    spin, x = sum(f.spin for f in factors), np.ones_like(sphere.phi)
    for f in factors:
        x = x * (np.conj(grid[f.name]) if f.conj else grid[f.name])
    out = np.zeros((top + 1, 2 * top + 1), complex)
    for (l, m), y in sphere.y(spin, top).items():
        out[l, top + m] = (sphere.w * x * y.conj()).sum()
    return out


def from_terms(spectrum, lmax, values, sky, sphere, grid):
    out = np.zeros(lmax + 1, complex)
    cl = lambda a, b: (a * b.conj()).sum(1) / (2 * np.arange(len(a)) + 1)
    arrays = {k: x for k, x in values.items() if np.ndim(x)}
    constants = {k: x for k, x in values.items() if not np.ndim(x)}

    def number(x, l=0):
        x = x.replace(lambda e: isinstance(e, sp.core.function.AppliedUndef), lambda e: sp.Float(arrays[e.func.__name__][l]))
        return complex(x.subs(ell, l).subs({s: constants[s.name] for s in x.free_symbols if s.name in constants}))

    def weighted(t, n):
        find = lambda x, y: sky[x + y] if x + y in sky else sky[y + x]
        return [sum(number(w, l) * find(*xy)[l] for xy, w in t.sky.items()) for l in range(n)]

    for t in spectrum.terms:
        alm = [product_alm(f, sphere, grid) for f in t.scan]
        mean = alm[0][0, 2 * LMAX] / np.sqrt(4 * np.pi) if len(alm) == 1 else 1
        if t.kind in ("direct", "mean"):
            x = mean * np.array(weighted(t, lmax + 1))
        elif t.kind == "fixed":
            x = cl(*alm)[: lmax + 1]
        elif t.kind == "monopole":
            x = 4 * np.pi * mean * np.eye(lmax + 1)[0]
        else:
            assert t.kind == "coupled"
            (a, b), H, S = t.three_j, cl(*alm), weighted(t, LMAX + 1)
            x = np.array([sum((2 * i + 1) * (2 * j + 1) / (4 * np.pi) * wigner3j(i, j, l, *a) * wigner3j(i, j, l, *b) * H[i] * S[j]
                              for i in range(len(H)) for j in range(LMAX + 1)) for l in range(lmax + 1)])
        x = number(t.coef) * x
        out += {"": x, "re": x.real, "im": x.imag}[t.part]
    return np.where(np.arange(lmax + 1) < spectrum.lmin, 0, out)


KINDS = {"by_hand": {"direct", "mean", "coupled"}, "synchronous": {"fixed", "monopole"}}


def spectra():
    for case in CASES:
        yield case.__name__, eb_spectra(*case(), FULL)
    yield "cross", eb_spectra(*build("spin 1 and 2")[0], ALL, CROSS["spin 1 and 2"][1]())
    yield "mask", {k: s.decouple().rest[k] for k, s in eb_spectra(W * pair()[0], stats=FULL).items()}
    pol, temp = by_hand()
    yield "raw", {"PP*": power_spectrum(pol, conj(pol), FULL), "TP": power_spectrum(temp, pol, FULL), "PP": power_spectrum(pol, stats=FULL)}


@pytest.mark.parametrize("case, cl", list(spectra()), ids=lambda x: x if isinstance(x, str) else "")
def test_terms_have_the_documented_value(case, cl, sphere, random_alm, rng):
    names = {x for s in cl.values() for x in s.components}
    sky = {x + y: rng.uniform(-1, 1, LMAX + 1) for x in names for y in names if x <= y}
    exprs = [x for s in cl.values() if s.source for pair in s.source.maps for x in pair if x is not None] or by_hand()
    alm, grid, _ = random_scan(exprs, sphere, random_alm)
    values, lmax = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}, 3
    kinds = set()
    for name in list(cl)[:: 2 if len(cl) > 4 else 1]:
        s = cl[name]
        want = s.evaluate(lmax, values, sky, alm)
        kinds |= {t.kind for t in s.terms}
        np.testing.assert_allclose(from_terms(s, lmax, values, sky, sphere, grid), np.where(np.arange(lmax + 1) < s.lmin, 0, want),
                                   atol=1e-11 * np.abs(want).max(), err_msg=name)
    assert kinds >= KINDS.get(case, set())


def test_weights_are_ordinary_functions_of_ell():
    (t,) = power_spectrum(V * eth(T)).terms
    assert (t.kind, t.sky) == ("coupled", {("T", "T"): ell * (ell + 1)})
    (t,) = power_spectrum(U * (b * P)).terms
    assert t.sky == {k: sp.Function("b")(ell) ** 2 for k in (("E", "E"), ("B", "B"))}
    assert t.three_j == ((-1, -2, 3), (-1, -2, 3)) and [(f.name, f.conj, f.spin) for f in t.scan[0]] == [("U", False, 1)]
    # the conjugate of both sides has the same value, so the shorter one is written. The lower row of the 3j symbol follows it
    (t,) = power_spectrum(conj(h(2)) * P).terms
    assert [(f.name, f.conj, f.spin) for f in t.scan[0]] == [("h(2,0)", False, 2)] and t.three_j == ((-2, 2, 0),) * 2
