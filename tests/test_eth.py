"""The operator ð and pointing offsets.

An offset detector is compared with the signal of a detector moved on the sphere together with its polarization axis (`moved`).
"""

import re
import sys
from math import factorial
from pathlib import Path

import numpy as np
import pytest

from direct import direct_cl, ylm_table
from latex_value import Reader
from spinspec import (
    Coeff, Orientation, Re, SignalModel, Sky, SkyStats, SpinError, cis, conj, eb_spectra, eth, eth_bar, phase,
    phi, pi, power_spectrum, psi,
)
from spinspec.algebra import LL, Factor
from spinspec.numeric import conjugate_alm, cross_spectrum
from test_numeric import LMAX, close

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import pointing  # noqa: E402

T, P, X = Sky("T", 0, real=True), Sky("P", 2), Sky("X", 1)
h, b = Orientation("h"), Coeff("b", real=True, ell=True)
rho, chi = Coeff("rho", real=True, latex=r"\rho"), Coeff("chi", real=True, latex=r"\chi")
ideal = T + Re(P * cis(-2 * psi))
with_hwp = T + Re(P * cis(-(2 * psi + 4 * phi)))
L = np.arange(LMAX + 1)


# ---------------------------------------------------------------- values of expressions (ð applies its √ factor one at a time)


def ladder(spin, eth):
    """(factor on a_lm after ð, spin). A negative eth is ð̄."""
    out = np.ones(LMAX + 1)
    for _ in range(abs(eth)):
        if eth > 0:
            out, spin = out * np.sqrt(np.maximum((L - spin) * (L + spin + 1), 0)), spin + 1
        else:
            out, spin = -out * np.sqrt(np.maximum((L + spin) * (L - spin + 1), 0)), spin - 1
    return out


def number(c, x, values):
    """Value of a coefficient: an array over ℓ = 0 … LMAX if it depends on ℓ."""
    c = c.subs({s: values[info[0]] for s, info in x.symbols.items() if not info[2]})
    return np.array([complex(c.subs({LL: l * (l + 1), **{s: values[i[0]][l] for s, i in x.symbols.items() if i[2]}}))
                     for l in range(LMAX + 1)])


def response(sky, filt, x, values):
    """{T, E, B: factor for each ℓ}."""
    base = Factor(sky.atom, sky.conj)
    return {k: complex(r) * ladder(base.spin, sky.eth) * number(filt, x, values) for k, r in base.response.items()}


def at_points(x, alm, theta, phi_, values=None, scan=None):
    """Values of the expression x at points on the sphere. `scan` is {(n, m): value of h_{n,m}}."""
    total = 0
    for (scans, sky, filt), c in x.terms.items():
        v = number(c, x, values or {})[0]
        for f in scans:
            mean = scan[f.atom.spin, f.atom.m]
            v = v * (np.conj(mean) if f.conj else mean)
        y = ylm_table(sky.spin, LMAX, theta, phi_)
        total = total + v * sum(
            r[l] * alm[k][l, LMAX + m] * y[l, m]
            for k, r in response(sky, filt, x, values or {}).items() for l, m in y
        )
    return total


@pytest.fixture()
def alm(random_alm):
    """Coefficients of T, E, B, E_X and B_X (real fields)."""
    spins = {"T": 0, "E": 2, "B": 2, "E_X": 1, "B_X": 1}
    return {k: (a + conjugate_alm(a, 0)) / 4 for k, a in ((k, random_alm(s)) for k, s in spins.items())}


@pytest.fixture()
def points(rng):
    return rng.uniform(0.4, 2.7, 6), rng.uniform(0, 2 * np.pi, 6)


# ---------------------------------------------------------------- ð


def test_eth_is_the_derivative(alm, points):
    """ð f = -(∂θ + i ∂φ/sinθ - s cotθ) f and ð̄ f = -(∂θ - i ∂φ/sinθ + s cotθ) f, checked with finite differences."""
    th, ph = points
    e = 1e-4
    for x in (T, P, X, conj(P), conj(X), eth_bar(eth_bar(eth_bar(P))), eth(T), eth(eth(X)), eth_bar(conj(P))):
        f = lambda dt=0, dp=0: at_points(x, alm, th + dt, ph + dp)
        slope = lambda g: (8 * (g(e) - g(-e)) - g(2 * e) + g(-2 * e)) / (12 * e)
        d_theta, d_phi = slope(f), slope(lambda dp: f(dp=dp))
        for op, sign in ((eth, 1), (eth_bar, -1)):
            want = -(d_theta + sign * (1j * d_phi / np.sin(th) - x.spin * f() / np.tan(th)))
            np.testing.assert_allclose(at_points(op(x), alm, th, ph), want, atol=1e-8 * np.abs(want).max())


def test_normal_form():
    assert [eth(x).spin for x in (T, P, conj(P))] == [1, 3, -1]
    assert [eth_bar(x).spin for x in (T, P, conj(P))] == [-1, 1, -3]
    for x in (T, P, X, conj(P), eth(P), eth_bar(eth_bar(T))):
        assert eth_bar(eth(x)) - eth(eth_bar(x)) == 2 * x.spin * x      # the commutator
        assert conj(eth(x)) == eth_bar(conj(x))
        assert eth(eth(eth_bar(x))) - eth_bar(eth(eth(x))) == -(4 * x.spin + 2) * eth(x)
    assert conj(eth(T)) == eth_bar(T) != eth(T)
    assert eth((2 + 1j) * T + b * T) == (2 + 1j) * eth(T) + b * eth(T)
    assert eth(T) + eth_bar(P) == eth_bar(P) + eth(T)
    with pytest.raises(SpinError):
        eth(T) + T
    for bad in (h(2) * T, Coeff("c") * h(1), Coeff("c")):
        with pytest.raises(ValueError, match="before multiplying by a scan field"):
            eth(bad)
    with pytest.raises(ValueError, match="not a single symbol"):
        eth(T).name


# ---------------------------------------------------------------- comparison with the definitions in SBM 0.5


def lap(x):
    """∇² = (ðð̄ + ð̄ð)/2"""
    return (eth(eth_bar(x)) + eth_bar(eth(x))) / 2


@pytest.mark.parametrize("signal, angle, dm", [(with_hwp, psi + chi, 0), (with_hwp, psi + phi + chi, 1)])
def test_offset_is_that_of_SBM(signal, angle, dm):
    """abs_pointing (fixed in the focal plane) and hwp_wedge (rotating with the HWP) of sbm.systematics.pointing."""
    u = rho * phase(-1, chi)
    first = {
        (1, dm): -u / 2 * eth(T),
        (1, 4 - dm): -conj(u) / 4 * eth_bar(P),
        (3, 4 + dm): -u / 4 * eth(P),
    }
    assert signal.displace(rho, angle) == signal + SignalModel(first)
    second = {
        (0, 0): rho**2 / 4 * lap(T),
        (2, 4): rho**2 / 8 * lap(P),
        (2, 2 * dm): u**2 / 8 * eth(eth(T)),
        (4, 4 + 2 * dm): u**2 / 16 * eth(eth(P)),
    }
    lowered = SignalModel._of({(0, 4 - 2 * dm): conj(u) ** 2 / 16 * eth_bar(eth_bar(P))})
    want = signal + SignalModel(first) + SignalModel(second) + lowered + lowered.conj()
    assert signal.displace(rho, angle, order=2) == want


def test_differential_pointing_is_that_of_SBM():
    """diff_pointing: (d_t - d_b)/2 for an orthogonal pair. Both offset directions are measured from the axis of detector t."""
    r, c = ([Coeff(n, real=True, det=i) for i in "tb"] for n in ("rho", "chi"))
    d_t = ideal.displace(r[0], psi + c[0], order=2)
    d_b = (T + Re(P * cis(-2 * (psi + pi / 2)))).displace(r[1], psi + c[1], order=2)
    ut, ub = (r[i] * phase(-1, c[i]) for i in (0, 1))
    half = (conj(ut) ** 2 + conj(ub) ** 2) / 32 * eth_bar(eth_bar(P))
    want = {
        (0, 0): (r[0] ** 2 - r[1] ** 2) / 8 * lap(T) + half + conj(half),
        (1, 0): -(ut - ub) / 4 * eth(T) - conj(ut + ub) / 8 * eth_bar(P),
        (2, 0): P / 2 + (ut**2 - ub**2) / 16 * eth(eth(T)) + (r[0] ** 2 + r[1] ** 2) / 16 * lap(P),
        (3, 0): -(ut + ub) / 8 * eth(P),
        (4, 0): (ut**2 + ub**2) / 32 * eth(eth(P)),
    }
    assert (d_t - d_b) / 2 == SignalModel(want)


def test_derivatives_written_by_hand():
    """Derivatives written term by term, or of the whole signal, are the same as displace."""
    assert pointing.by_hand()[0] == pointing.one_detector()[0]
    u = rho * phase(-1, chi)
    for d, angle, turn in ((ideal, psi, 0), (with_hwp, psi + phi, 1)):
        by_hand = d - u / 2 * eth(d) * cis(-angle) - conj(u) / 2 * eth_bar(d) * cis(angle)
        assert by_hand == d.displace(rho, angle + chi)
    assert eth(Re(X * cis(-psi))).component(1) == eth(X) / 2
    for bad in (lambda: ideal + Re(eth(T) * cis(psi)), lambda: ideal + Re(eth(P) * cis(-2 * psi)), lambda: eth(ideal)):
        with pytest.raises(SpinError):
            bad().check()
    with pytest.raises(ValueError, match="is not real"):
        (ideal + eth(T) * cis(-psi)).check()                                 # the conjugate term is missing
    with pytest.raises(TypeError, match="expression of sky fields or on a signal"):
        eth("T")


def test_the_first_order_offset_in_Q_and_U(alm, points):
    """The Q, U formulas of the README. They agree with ð if the cotθ terms are included, and disagree otherwise."""
    th, ph = points
    a, r, x, eps = 0.8, 0.01, 0.5, 1e-4
    f = lambda s, dt=0, dp=0: at_points(s, alm, th + dt, ph + dp)
    slope = lambda s, **k: sum(w * f(s, **{n: j * v for n, v in k.items()})
                               for j, w in ((1, 8), (-1, -8), (2, -1), (-2, 1))) / 12 / eps
    along = lambda s: np.cos(a) * slope(s, dt=eps) + np.sin(a) * slope(s, dp=eps) / np.sin(th)
    p, dp, cot = f(P), along(P), 2 * np.sin(a) / np.tan(th)
    form = lambda k: r * (along(T).real + (dp.real - k * cot * p.imag) * np.cos(2 * x)
                          + (dp.imag + k * cot * p.real) * np.sin(2 * x))
    u = -r / 2 * np.exp(-1j * a)
    want = 2 * (u * f(eth(T))).real + ((u * f(eth(P)) + np.conj(u) * f(eth_bar(P))) * np.exp(-2j * x)).real
    np.testing.assert_allclose(form(1), want, atol=1e-8 * np.abs(want).max())
    assert np.abs(form(0) - want).max() > 1e-2 * np.abs(want).max()


def test_displace_errors():
    for bad in (chi, 2 * psi, phi + chi, -psi):
        with pytest.raises(ValueError, match="psi exactly once"):
            ideal.displace(rho, bad)
    for bad in (Coeff("c"), b, 1j, T):
        with pytest.raises(ValueError, match="must be real"):
            ideal.displace(bad, psi)
    with pytest.raises(ValueError, match="order"):
        ideal.displace(rho, psi, order=0)


# ---------------------------------------------------------------- comparison with detectors that are actually moved


def moved(alm, theta, phi_, axis, alpha, rho_):
    """Signal of a detector with axis `axis`, moved from (theta, phi_) along a great circle toward alpha by rho_. No series."""

    def frame(t, p):
        st, ct, sp, cp = np.sin(t), np.cos(t), np.sin(p), np.cos(p)
        return np.array([st * cp, st * sp, ct]), np.array([ct * cp, ct * sp, -st]), np.array([-sp, cp, 0 * sp])

    r, e_t, e_p = frame(theta, phi_)
    out = []
    for a, u in zip(alpha, axis):
        t = np.cos(a) * e_t + np.sin(a) * e_p
        side = np.cross(r, t)
        q, t2 = np.cos(rho_) * r + np.sin(rho_) * t, np.cos(rho_) * t - np.sin(rho_) * r
        th, ph = np.arccos(q[2]), np.arctan2(q[1], q[0])
        _, f_t, f_p = frame(th, ph)
        v = np.cos(u - a) * t2 + np.sin(u - a) * side            # the angle between the axis and the path stays the same
        value = {x: at_points(s, alm, np.array([th]), np.array([ph]))[0] for x, s in (("T", T), ("P", P))}
        out.append(value["T"].real + (value["P"] * np.exp(-2j * np.arctan2(v @ f_p, v @ f_t))).real)
    return np.array(out)


@pytest.mark.parametrize("signal, turn", [(ideal, 0), (with_hwp, 0), (with_hwp, 1)])
def test_average_of_a_moved_detector(signal, turn, alm, rng):
    """It approaches the average TOD of the moved detector as ρ^(order+1). With turn = 1, the offset rotates with the HWP."""
    a, f = rng.uniform(0, 2 * np.pi, (2, 5))
    m = 4 if signal is with_hwp else 0
    theta, phi_, chi_ = 1.1, 0.6, 0.7
    scan = {(n, k): np.exp(1j * (n * a + k * f)).mean() for n in range(10) for k in range(-15, 16)}
    tod = {r: moved(alm, theta, phi_, a + m / 2 * f, a + turn * f + chi_, r) for r in (0.02, 0.01)}
    for order in (1, 2, 3):
        d = signal.displace(rho, psi + turn * phi + chi, order)
        error = {0.02: 0, 0.01: 0}
        for n, k in ((0, 0), (1, 0), (2, m), (3, 1), (4, 2 * m)):
            x = d.project(h, n, k)
            for r, samples in tod.items():
                got = at_points(x, alm, np.array([theta]), np.array([phi_]), {"rho": r, "chi": chi_}, scan)[0]
                error[r] += abs(got - (samples * np.exp(1j * (n * a + k * f))).mean()) ** 2
        assert np.sqrt(error[0.02]) < 10 * (0.02 * LMAX) ** (order + 1) / factorial(order + 1)
        assert np.sqrt(error[0.02] / error[0.01]) == pytest.approx(2 ** (order + 1), rel=0.05)


# ---------------------------------------------------------------- spectra


@pytest.fixture()
def scans(sphere, random_alm):
    """Coefficients of h1 … h6, and their values on the grid."""
    a = {n: random_alm(n, LMAX + 2) for n in range(1, 7)}
    return {h(n).name: v for n, v in a.items()}, {(n, 0): sphere.field(v, n) for n, v in a.items()}


def direct_terms(x, H, values):
    one = np.ones_like(H[2, 0])
    out = []
    for (scan, sky, filt), c in x.terms.items():
        field = one
        for f in scan:
            v = H[f.atom.spin, f.atom.m]
            field = field * (v.conj() if f.conj else v)
        out.append((number(c, x, values)[0], field, sky.spin, response(sky, filt, x, values)))
    return out


FORMS = {
    1: lambda d: d.displace(rho, psi + chi),
    2: lambda d: d.displace(rho, psi + chi, 2),
    # derivatives written by hand, with a separate coefficient in each term, which no offset can give
    "by hand": lambda d: d + Re(Coeff("c") * eth(T) * cis(-psi) + Coeff("e") * eth_bar(P) * cis(-psi)
                                + rho * eth(P) * cis(-3 * psi)),
}


@pytest.mark.parametrize("order", FORMS)
def test_spectra_match_direct_integration(order, sphere, scans, sky, rng):
    sky = {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}
    stats = SkyStats(nonzero=["TB", "EB"])
    h_lm, H = scans
    values = {"rho": 0.3, "chi": 0.7, "c": 0.4 - 0.3j, "e": -0.2 + 0.5j, "b": rng.uniform(0.5, 1, LMAX + 1)}
    d = FORMS[order](b * T + Re(b * P * cis(-2 * psi)))
    t, p = d.project(h), 2 * d.project(h, 2)
    A = {"t": (direct_terms(t, H, values), 0), "p": (direct_terms(p, H, values), 2),
         "c": (direct_terms(conj(p), H, values), -2)}
    tt, pp, pc, tp = (direct_cl(sphere, A[i][0], A[j][0], (A[i][1], A[j][1]), LMAX, sky, LMAX)
                      for i, j in ("tt", "pp", "pc", "tp"))
    out = {k: v.evaluate(LMAX, values, sky, h_lm) for k, v in eb_spectra(p, t, stats).items()}
    close(out["TT"], tt)
    close(out["EE"], (pp.real + pc.real) / 2)
    close(out["BB"], (pp.real - pc.real) / 2)
    close(out["EB"], pc.imag / 2)
    close(out["TE"], np.where(L >= 2, -tp.real, 0))
    close(out["TB"], np.where(L >= 2, tp.imag, 0))
    close(power_spectrum(t, p, stats).evaluate(LMAX, values, sky, h_lm), tp)


def reader(sky, h_lm, values):
    """Values for the h_n in the LaTeX, and for T and P with ð applied."""

    def h_of(label):
        n = int(re.fullmatch(r"\{\}_\{(-?\d+),0\}\\tilde\{h\}", label)[1])
        a = h_lm[h(abs(n)).name]
        return a if n > 0 else conjugate_alm(a, -n)

    fields = {f.latex: f for x in (T, P) for (_, s, _) in x.terms for c in (s, s.conjugate())
              for f in (Factor(s.atom, c.conj, k) for k in range(-4, 5))}
    fields |= {k: {k: np.ones(LMAX + 1)} for k in "EB"}

    def sky_cl(a, b):
        a, b = (f if isinstance(f, dict) else response(f, LL / LL, T, {}) for f in (fields[a], fields[b]))
        return sum(r * np.conj(q) * sky.get(x + y, sky.get(y + x)) for x, r in a.items() for y, q in b.items())

    scan_cl = lambda a, b: cross_spectrum(h_of(a), h_of(b))
    return Reader(values, scan_cl, sky_cl, l1_max=LMAX + 2, l2_max=LMAX)


@pytest.mark.parametrize("order, expand", [(1, True), (1, False), (2, True)])
def test_the_printed_formula_has_the_right_value(order, expand, sphere, scans, sky, rng):
    """Values read back from the LaTeX output, and direct integration."""
    sky = {**sky, "TB": 0 * L, "EB": 0 * L}
    h_lm, H = scans
    values = {"rho": 0.3, "chi": 0.7, "b": rng.uniform(0.5, 1, LMAX + 1)}
    p = 2 * (b * T + Re(b * P * cis(-2 * psi))).displace(rho, psi + chi, order).project(h, 2)
    A, C = direct_terms(p, H, values), direct_terms(conj(p), H, values)
    pp, pc = (direct_cl(sphere, A, Y, (2, t), LMAX, sky, LMAX)[4] for Y, t in ((A, 2), (C, -2)))
    want = {"EE": (pp + pc).real / 2, "BB": (pp - pc).real / 2, "EB": pc.imag / 2}
    read = reader(sky, h_lm, {r"\rho": values["rho"], r"\chi": values["chi"], "b": values["b"]}).read
    out = eb_spectra(p)
    for k in want if order == 1 else ["BB"]:
        assert read(out[k].latex(expand))({r"\ell": 4}) == pytest.approx(want[k], rel=1e-11)
    if order == 1:
        assert read(power_spectrum(p, conj(p)).latex(expand))({r"\ell": 4}) == pytest.approx(pc, rel=1e-11)
        q = (T + Re(P * cis(-2 * psi))).displace(rho, psi + chi).project(h, 1)      # an odd sum of spins
        want = direct_cl(sphere, direct_terms(q, H, values), A, (1, 2), LMAX, sky, LMAX)[4]
        assert read(power_spectrum(q, p).latex(expand))({r"\ell": 4}) == pytest.approx(want, rel=1e-11)


@pytest.mark.parametrize("pol", [P, 0 * P])
def test_the_printed_formula_of_a_pair(pol, scans, sky):
    """Different offsets for each detector. The long coefficients also test their simplification."""
    h_lm, _ = scans
    values = {"rho[1]": 0.2, "rho[2]": 0.3, "chi[1]": 0.7, "chi[2]": -0.4}
    model = pointing.orthogonal_pair(pol=pol)[1]
    read = reader(sky, h_lm, {info[1]: values[info[0]] for info in model.symbols.values()}).read
    for k, cl in {**eb_spectra(model), "PP": power_spectrum(model)}.items():
        want = cl.evaluate(LMAX, values, sky, h_lm)[4]
        assert read(cl.latex(expand=True))({r"\ell": 4}) == pytest.approx(want, rel=1e-11)


def test_latex():
    assert eth(eth(conj(P))).latex() == r"\eth^{2} P^{*}"
    assert eth_bar(eth(T)).latex() == r"-\ell(\ell+1)\, T"
    assert (T + rho**2 / 4 * lap(T)).latex() == r"\left[ 1 - \frac{\rho^{2}}{4}\, \ell(\ell+1) \right]\, T"
    assert lap(P).latex() == r"-\left(\ell(\ell+1) - 4\right)\, P"
    x = h(1) * eth(T)
    assert power_spectrum(x).latex().endswith(r"C_{\ell_2}^{\eth T\, \eth T}")
    assert power_spectrum(x).latex(expand=True).endswith(r"\ell_2(\ell_2+1)\, C_{\ell_2}^{T T}")
    assert power_spectrum(h(3) * eth_bar(T)).latex().endswith(r"C_{\ell_2}^{\eth T\, \eth T}")
    y = power_spectrum(h(1) * eth_bar(P), h(-1) * eth(P)).latex(expand=True)
    assert r"\sqrt{(\ell_2-2)(\ell_2-1)(\ell_2+2)(\ell_2+3)}\, \left( C_{\ell_2}^{E E} + C_{\ell_2}^{B B} \right)" in y
    d = SignalModel({(0, 0): T}).displace(rho, psi + chi, 2)
    assert eb_spectra(2 * d.project(h, 2))["BB"].latex(expand=True).startswith(
        "\\begin{aligned}\nC_{\\ell}^{\\hat{B}\\hat{B}} &= \\frac{\\rho^{4} \\sin^{2}{\\left(2 \\chi \\right)}}{16}"
        "\\, (\\ell-1)\\ell(\\ell+1)(\\ell+2)\\, C_{\\ell}^{T T}"
    )



def test_no_floats_in_the_coefficients():
    x = h(-1) * eth_bar(P) + h(1) * eth_bar(eth_bar(eth_bar(P)))      # the differentiated fields have spins 1 and -1
    y = h(-3) * eth(P) + h(1) * eth_bar(conj(X)) * h(1)
    for z in (power_spectrum(x), power_spectrum(y), power_spectrum(x, y), power_spectrum(y, conj(y))):
        assert not re.search(r"\d\.\d", z.latex(expand=True) + z.latex())
