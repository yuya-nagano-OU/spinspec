"""The short form of `compact()`. Values read back from its LaTeX against `evaluate` (which agrees with direct integration)."""

from functools import lru_cache

import numpy as np
import pytest

from latex_value import Reader
from spinspec import (
    Basis, Coeff, Mueller, Orientation, Re, Scan, Sky, SkyStats, cis, conj, cos, eb_spectra, eth, eth_bar, map_make,
    phase, phi, pi, power_spectrum, psi, sin,
)
from spinspec.algebra import ONE, Expr, Factor
from spinspec.map_making import scan_value
from spinspec.numeric import conjugate_alm, cross_spectrum
from test_numeric import LMAX

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
real = lambda name, latex=None, **k: Coeff(name, real=True, latex=latex, **k)
g1, g2 = (real("g", det=i) for i in (1, 2))
eps, A, T0, q1, q2 = real("eps", r"\epsilon"), real("A"), real("T0", "T_0"), real("q1", r"\varphi_1"), real("q2", r"\varphi_2")
rho, chi, Delta, b, c = real("rho", r"\rho"), real("chi", r"\chi"), real("Delta", r"\Delta"), real("b", ell=True), Coeff("c")
ideal, turned = (T + Re(P * cis(-2 * (psi + x))) for x in (0, pi / 2))
VALUES = {"g[1]": 0.3, "g[2]": -0.4, "eps": 0.6, "A": 1.3, "T0": 0.8, "q1": 0.5, "q2": -1.2, "rho": 0.35, "chi": 0.9,
          "Delta": 0.25, "c": 0.7 - 0.4j}
LATEX = {r"g^{(1)}": 0.3, r"g^{(2)}": -0.4, r"\epsilon": 0.6, "A": 1.3, "T_0": 0.8, r"\varphi_1": 0.5, r"\varphi_2": -1.2,
         r"\rho": 0.35, r"\chi": 0.9, r"\Delta": 0.25, "c": VALUES["c"]}


def twice_real(x):
    return x + conj(x)


# ---------------------------------------------------------------- estimators (P̂, T̂)


def simple():
    """An average without solving a matrix."""
    d = (1 + g1) * ideal
    return 2 * d.project(h, 2), d.project(h)


def pair_difference():
    return map_make((h, ((1 + g1) * ideal - (1 + g2) * turned) / 2), Basis.qu()).P, None


def solved(d, hwp=False):
    m = map_make((h, d), Basis.iqu(hwp))
    return m.P, m.T


def pointing():
    """Offsets to second order. Scan fields of negative spin and ℓ-dependent factors appear."""
    return solved((T + Re(P * cis(-2 * (psi + Delta)))).displace(rho, psi + chi, 2))


def hwp():
    """Leakage of T, leakage from P to T, a rotation of polarization, and a transmission that varies at 2f."""
    M = Mueller(II=1 + g1 * cos(2 * phi + q2), QI=eps * cos(2 * phi + q1), UI=eps * sin(2 * phi + q1), IQ=g2, QU=g1)
    return solved(M.signal(T, P), hwp=True)


def synchronous():
    """A signal that does not depend on the sky, including a uniform term."""
    return solved(T + Re(P * cis(-(2 * psi + 4 * phi))) + A * cos(4 * phi + q2) + T0 + eps * cos(2 * phi + q1), hwp=True)


U, V, W, R, X4 = Scan("U", 1), Scan("V", 0), Scan("W", -1), Scan("R", 0, real=True), Scan("X4", 4)


def by_hand():
    """Complex spin-0 fields with nonzero mean, products of scan fields, ℓ-dependent and complex coefficients, conjugates."""
    pol = (phase(-2, Delta) * P + eps * V * P + U * U * (b * T) + c * conj(W) * eth(T) + rho * X4 * conj(P)
           + W * eth(P) + U * U * T / 2 + R * (b * P) + U * conj(U) * P + c * U * U)
    return pol, T + R * T + twice_real(c * U * U * conj(P)) + twice_real(W * eth(T)) + A * U * conj(U) + T0


CASES = [simple, pair_difference, pointing, hwp, synchronous, by_hand]


# ---------------------------------------------------------------- values


def random_scan(exprs, sphere, random_alm):
    """Random numbers for the scan fields in a formula. ({name: h_ℓm}, {name: values on the grid}, {LaTeX: expression})"""
    atoms = {f.atom for x in exprs if x is not None for scan, *_ in x.terms for f in scan}
    alm, grid = {}, {}
    for a in sorted(atoms, key=lambda a: a.name):
        x = random_alm(a.spin)
        alm[a.name] = (x + conjugate_alm(x, 0)) / 2 if a.real else x
        grid[a.name] = sphere.field(alm[a.name], a.spin)
    names = {f.latex: Expr({((f,), None, ONE): ONE}) for a in atoms for f in (Factor(a), Factor(a).conjugate())}
    return alm, grid, names


def reader(fields, sphere, grid, names, sky=None, bl=None):
    """A `Reader` for the LaTeX of compact and of mixing matrices. C^{uv} of scan fields comes from E and B of the defined field.

    `fields` has the definitions such as F_{…}, as {LaTeX: expression}.
    """
    top = 2 * LMAX  # products of at most two scan fields

    @lru_cache(None)
    def field(label):
        star = label.endswith("^{*}") and label.removesuffix("^{*}") in fields  # F_{…}^{*}
        base = label.removesuffix("^{*}") if star else label
        x = fields[base] if base in fields else np.prod([names[k] for k in base.split(r"\, ")])
        x = conj(x) if star else x
        assert x.spin >= 0
        return x.spin, np.broadcast_to(scan_value(x, grid, VALUES), sphere.theta.shape)

    @lru_cache(None)
    def eb(label):
        """F = -(E + iB) as in healpy. For spin 0, F = E + iB."""
        spin, values = field(label)
        a = np.zeros((top + 1, 2 * top + 1), complex)
        for (l, m), y in sphere.y(spin, top).items():
            a[l, top + m] = (sphere.w * values * y.conj()).sum()
        other, sign = (-1) ** spin * conjugate_alm(a, spin), -1 if spin else 1
        return {"E": sign * (a + other) / 2, "B": sign * (a - other) / 2j}

    masks = {f.latex for x in names.values() for (scan, *_) in x.terms for f in scan if f.is_mask}
    is_mask = lambda u: u in masks or u.startswith("(")  # a product of masks is (V\, W)
    part = lambda u, label: eb(u.strip("()"))["E"] if is_mask(u) else eb(label)[u]

    def eb_cl(u, v, a, b_):
        cl = cross_spectrum(part(u, a), part(v, b_))
        np.testing.assert_allclose(cl.imag, 0, atol=1e-12)
        return cl.real

    mean = lambda label: (sphere.w * field(label)[1]).sum() / (4 * np.pi)
    sky_cl = lambda x, y: sky[x + y] if x + y in sky else sky[y + x]
    return Reader({**LATEX, "b": bl}, None, sky_cl, mean, top, LMAX, eb_cl, is_mask)


def read(compact, sphere, grid, names, sky, bl):
    """The function read from the LaTeX of compact."""
    return reader(compact.fields, sphere, grid, names, sky, bl).read(compact.latex())


@pytest.mark.parametrize("stats", [None, SkyStats(nonzero=["TB", "EB"])], ids=["default", "TB, EB"])
@pytest.mark.parametrize("case", CASES)
def test_value_of_the_latex(case, stats, sphere, random_alm, rng, sky):
    pol, temp = case()
    check_latex(eb_spectra(pol, temp, stats), bool(stats), sphere, random_alm, rng, sky)


def check_latex(spectra, full, sphere, random_alm, rng, sky):
    pol, temp = spectra["BB"].source.first
    if full:
        sky = {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}
    alm, grid, names = random_scan((pol, temp), sphere, random_alm)
    bl, lmax = rng.uniform(0.5, 1.5, LMAX + 1), 3
    for name, spectrum in spectra.items():
        want = spectrum.evaluate(lmax, {**VALUES, "b": bl}, sky, alm)
        f = read(spectrum.compact(), sphere, grid, names, sky, bl)
        got = np.array([f({r"\ell": l}) if l >= spectrum.lmin else 0 for l in range(lmax + 1)])
        assert np.abs(want[spectrum.lmin:]).max() > 1e-4, name
        np.testing.assert_allclose(got, np.where(np.arange(lmax + 1) >= spectrum.lmin, want, 0),
                                   atol=1e-11 * np.abs(want).max(), err_msg=name)


# ---------------------------------------------------------------- form


SUM = r"\sum_{\ell_1, \ell_2} \frac{(2\ell_1+1)(2\ell_2+1)}{4\pi}\, "
J2 = r"\begin{pmatrix} \ell_1 & \ell_2 & \ell \\ -2 & 0 & 2 \end{pmatrix}^{2}\, "
CASES_OF = (r"\begin{cases} C_{\ell_1}^{B B}\left[ %s \right] & \ell_1+\ell_2+\ell\ \text{even} \\ "
            r"C_{\ell_1}^{E E}\left[ %s \right] & \ell_1+\ell_2+\ell\ \text{odd} \end{cases}\, C_{\ell_2}^{T T}")


def test_one_scan_field_keeps_its_name():
    cl = eb_spectra(pair_difference()[0])
    BB = cl["BB"].compact()
    assert BB.latex(multiline=False) == (
        r"C_{\ell}^{\hat{B}\hat{B}} = \frac{\left(g^{(1)} + g^{(2)} + 2\right)^{2}}{4}\, C_{\ell}^{B B} "
        r"+ \left(g^{(1)} - g^{(2)}\right)^{2}\, " + SUM + J2 + CASES_OF % (("K_{2,0}",) * 2))
    assert BB.definitions() == [] and BB.fields == {}
    assert cl["EB"].compact().latex().endswith(r"(-1)^{\ell_1+\ell_2+\ell}\, C_{\ell_1}^{E B}\left[ K_{2,0} \right]\, C_{\ell_2}^{T T}")


def test_scan_fields_of_one_sky_field_are_summed_first():
    d = Mueller(QI=eps * cos(2 * phi + q1), UI=eps * sin(2 * phi + q1)).signal(T, P) + A * cos(4 * phi + q2)
    BB = eb_spectra(map_make((h, d), Basis.iqu(hwp=True)).P)["BB"].compact()
    assert BB.latex(multiline=False) == (
        r"C_{\ell}^{\hat{B}\hat{B}} = C_{\ell}^{B B} + \epsilon^{2}\, " + SUM + J2 + CASES_OF % (("F_{T}",) * 2)
        + r" + A^{2}\, C_{\ell}^{B B}\left[ F_{0} \right]")
    assert BB.definitions() == [
        rf"F_{{{s}}} = e^{{i \varphi_{i}}}\, K_{{(2,4),(0,-4)}} + e^{{- i \varphi_{i}}}\, K_{{(2,4),(0,4)}}" for s, i in (("T", 1), ("0", 2))]
    assert all(x in BB._repr_latex_() for x in (BB.latex(), *BB.definitions()))


def test_errors():
    with pytest.raises(ValueError, match="eb_spectra"):
        power_spectrum(P).compact()
    with pytest.raises(ValueError, match="real=True"):
        eb_spectra(P + h(2) * (Coeff("w", ell=True) * T))["BB"].compact()
