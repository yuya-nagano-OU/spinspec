"""C_ℓ of terms without a sky field (such as an HWP synchronous signal, which does not depend on the sky).

They are compared with direct integration: fixed maps are split into E and B and squared, and `direct_cl` averages sky terms.
"""

import numpy as np
import pytest

from direct import direct_cl
from latex_value import Reader
from spinspec import (Basis, Coeff, Mueller, Orientation, Scan, Sky, conj, cos, eb_spectra, map_make, phase, phi, pi,
                      power_spectrum, sin)
from spinspec.algebra import Factor
from spinspec.numeric import conjugate_alm, cross_spectrum
from test_numeric import LMAX

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
A, eps, q, xi, T0 = (Coeff(x, real=True) for x in ("A", "eps", "q", "xi", "T0"))
VALUES = {"A": 0.7, "eps": 0.25, "q": 0.4, "xi": 0.37, "T0": 1.1}
basis = Basis.iqu(hwp=True)


def synchronous():
    """Leakage of T (including 4f from the mean T0 of the sky), polarized emission from the HWP, and an unpolarized 2f."""
    M = Mueller(QI=eps * cos(2 * phi + q), UI=eps * sin(2 * phi + q), I=0.3 + A * cos(2 * phi + q), Q=0.5, U=-0.2)
    m = map_make((h.rotate(-xi), M.signal(T + T0, P, xi).rotate(-xi)), basis)
    return m.T, m.P


def by_hand():
    """Real scan fields, products of scan fields, a uniform term, and the same scan field as a sky term."""
    W = Scan("W", 0, real=True)
    return (T + A + eps * W + (1 + 2j) * h(2) * h(-4) * h(2) + (1 - 2j) * h(-2) * h(4) * h(-2) + 0.3 * W * T,
            P + A * h(2) * T + phase(1, q) * h(2) + 1j * h(4) * h(-2) * eps + h(-2) * h(4))


def fields_of(*exprs):
    return {f.atom.name: f.atom for x in exprs for scan, _, _ in x.terms for f in scan}


@pytest.fixture(params=[synchronous, by_hand])
def case(request, sphere, random_alm):
    t, p = request.param()
    alm = {}
    for name, atom in fields_of(t, p).items():
        # only low ℓ in by_hand, so that direct integration is exact even for products of fields (h_4 needs ℓ = 4)
        a = random_alm(atom.spin) * (np.arange(LMAX + 1) <= (LMAX if request.param is synchronous else 4))[:, None]
        alm[name] = (a + conjugate_alm(a, 0)) / 2 if atom.real else a
    grid = {name: sphere.field(a, fields_of(t, p)[name].spin) for name, a in alm.items()}

    def split(x):
        """(fixed map, list of sky terms)"""
        fixed, sky = np.zeros_like(sphere.theta, complex), []
        for (scan, s, _), c in x.terms.items():
            H = np.full_like(fixed, complex(c.subs({y: VALUES[str(y)] for y in c.free_symbols})))
            for f in scan:
                H = H * (grid[f.atom.name].conj() if f.conj else grid[f.atom.name])
            if s is None:
                fixed = fixed + H
            else:
                sky.append((1, H, s.spin, {k: complex(r) for k, r in s.response.items()}))
        return fixed, sky

    return t, p, alm, split


def close(got, want):
    np.testing.assert_allclose(got, want, atol=1e-12 * np.abs(want).max(), rtol=0)


def test_spectra_are_those_of_the_fixed_map_plus_the_sky(case, sphere, sky):
    t, p, alm, split = case
    (t0, ts), (p0, ps), (_, pc) = split(t), split(p), split(conj(p))
    a = {s: {lm: (sphere.w * f * y.conj()).sum() for lm, y in sphere.y(s, LMAX).items()}
         for s, f in ((0, t0), (2, p0), (-2, p0.conj()))}
    maps = {"T": a[0], "P": a[2],                                                # P = -(E + iB), P* = -(E - iB)
            "E": {k: -(a[2][k] + a[-2][k]) / 2 for k in a[2]}, "B": {k: 1j * (a[2][k] - a[-2][k]) / 2 for k in a[2]}}

    def fixed(x, y):
        out = np.zeros(LMAX + 1, complex)
        for k in maps[x].keys() & maps[y].keys():
            out[k[0]] += maps[x][k] * maps[y][k].conj() / (2 * k[0] + 1)
        return out

    mean = lambda x, y, s: direct_cl(sphere, x, y, s, LMAX, sky, LMAX)
    pp, px, tp = mean(ps, ps, (2, 2)), mean(ps, pc, (2, -2)), mean(ts, ps, (0, 2))
    tt = mean(ts, ts, (0, 0))
    want = {"TT": tt, "EE": (pp + px.real) / 2, "BB": (pp - px.real) / 2, "EB": px.imag / 2, "TE": -tp.real, "TB": tp.imag}
    out = eb_spectra(p, t)
    for k, s in out.items():
        extra = fixed(*k)
        assert np.abs(extra).max() > 0.01
        close(s.evaluate(LMAX, VALUES, sky, alm), want[k] + extra.real)
    close(power_spectrum(p).evaluate(LMAX, VALUES, sky, alm), pp + fixed("P", "P"))
    close(power_spectrum(t, p).evaluate(LMAX, VALUES, sky, alm), tp + fixed("T", "P"))


def test_the_printed_formula_has_the_right_value(case, sky, sphere):
    t, p, alm, _ = case
    atoms = fields_of(t, p)
    maps = {f.latex: (sphere.field(alm[n], a.spin) if not f.conj else sphere.field(alm[n], a.spin).conj(), f.spin)
            for n, a in atoms.items() for f in (Factor(a), Factor(a, True))}

    def field(label):
        """name in the output (also of a product) → (map, spin)"""
        out, spin = np.ones_like(sphere.theta, complex), 0
        while label:
            name = next(k for k in sorted(maps, key=len, reverse=True) if label.removeprefix(r"\left(").startswith(k))
            rest = label.removeprefix(r"\left(")[len(name):]
            power = 1
            if label.startswith(r"\left("):
                assert rest.startswith(r"\right)^{"), rest
                power, rest = int(rest[9]), rest[11:]
            out, spin, label = out * maps[name][0] ** power, spin + power * maps[name][1], rest.removeprefix(r"\, ")
        return out, spin

    def scan_cl(a, b):
        L, out = 2 * LMAX, []
        for x, s in (field(a), field(b)):
            z = np.zeros((L + 1, 2 * L + 1), complex)
            for (l, m), y in sphere.y(s, L).items():
                z[l, L + m] = (sphere.w * y.conj() * x).sum()
            out.append(z)
        return cross_spectrum(*out)

    mean = lambda label: (sphere.w * field(label)[0]).sum() / (4 * np.pi)
    names = {info[1]: VALUES[info[0]] for info in {**p.symbols, **t.symbols}.values()}
    sky_cl = lambda a, b: sky.get(a + b, sky.get(b + a))
    read = Reader(names, scan_cl, sky_cl, mean, 2 * LMAX, LMAX).read
    for cl in eb_spectra(p, t).values():
        f, want = read(cl.latex(expand=True)), cl.evaluate(LMAX, VALUES, sky, alm)
        for l in (cl.lmin, 3):
            assert f({r"\ell": l}) == pytest.approx(want[l], rel=1e-10)


# ---------------------------------------------------------------- cases that can be checked by hand


def test_uniform_terms_are_only_the_monopole():
    W = Scan("W", 0, real=True)
    s = power_spectrum(T + A + eps * W)
    assert s.latex(multiline=False) == (
        r"C_{\ell} = C_{\ell}^{T T} + A^{2}\, 4\pi\, \delta_{\ell 0} "
        r"+ 2 A eps\, 4\pi\, \left\langle W \right\rangle_{\Omega}\, \delta_{\ell 0} + eps^{2}\, C_{\ell}^{W,\, W}")
    w = np.zeros((3, 5), complex)
    w[0, 2] = 0.6 * np.sqrt(4 * np.pi)                      # a uniform field W = 0.6
    got = s.evaluate(2, VALUES, {"TT": [1, 2, 3]}, {"W": w})
    np.testing.assert_allclose(got, [1 + 4 * np.pi * (0.7 + 0.25 * 0.6) ** 2, 2, 3], rtol=1e-13)


def test_4f_leaks_through_h2():
    """For a fast HWP, A cos(4φ + q) adds A e^{-iq} h_{2,0} to P̂, and 2f gives exactly 0."""
    fast = Orientation("h", fast_hwp=True)
    ideal = Mueller().signal(T, P)
    four, two = (map_make((fast, ideal + A * cos(k * phi + q)), basis) for k in (4, 2))
    assert four.P == P + A * phase(-1, q) * h(2)
    assert two.P == P and two.T == T
    H2, H2c = r"{}_{2,0}\tilde{h}", r"{}_{-2,0}\tilde{h}"
    assert eb_spectra(four.P)["BB"].latex(expand=True, multiline=False) == (
        r"C_{\ell}^{\hat{B}\hat{B}} = C_{\ell}^{B B} "
        rf"+ \frac{{A^{{2}}}}{{2}}\, C_{{\ell}}^{{{H2},\, {H2}}} "
        rf"- \frac{{A^{{2}}}}{{2}}\, \mathrm{{Re}}\left[ e^{{- 2 i q}}\, C_{{\ell}}^{{{H2},\, {H2c}}} \right]")


def test_templates_take_the_signal_away():
    d = Mueller(I=A * cos(4 * phi + q), Q=eps).signal(T, P)
    m = map_make((h, d), basis.extend([(0, 2), (0, 4)]))
    assert m.T == T and m.P == P
    assert m.component(0, 4) == A * phase(-1, q) and m.component(0, 2) == eps


def test_orthogonal_pair():
    """In an orthogonal pair with the same scan, unpolarized 2f vanishes from P̂ and polarized 2f remains (the reverse in T̂)."""
    def solve(M):
        return map_make([(h.rotate(-x), M.signal(T, P, x).rotate(-x)) for x in (0, pi / 2)], basis)

    plain, polarized = solve(Mueller(I=A * cos(2 * phi))), solve(Mueller(Q=A))
    assert plain.P == P and plain.T != T
    assert polarized.P != P and polarized.T == T


def test_emission_is_that_of_litebird_sim():
    """A cos 2(φ - ξ), as in compute_2f_for_one_sample of hwp_diff_emiss.py"""
    assert Mueller(Q=A).signal(T, P, xi) == Mueller().signal(T, P, xi) + A * cos(2 * (phi - xi))


def test_errors():
    b = Coeff("b", real=True, ell=True)
    with pytest.raises(ValueError, match="without a sky field"):
        power_spectrum(b * T + b)
    s = power_spectrum(P + A * h(2))
    with pytest.raises(ValueError, match="up to ell = 4"):
        s.evaluate(4, VALUES, {"EE": np.ones(5), "BB": np.ones(5)}, {"h(2,0)": np.zeros((4, 7))})
    with pytest.raises(KeyError, match="h_lm"):
        s.evaluate(4, VALUES, {"EE": np.ones(5), "BB": np.ones(5)})
