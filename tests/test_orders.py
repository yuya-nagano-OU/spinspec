"""Orders in small quantities: `truncate`, `order`, `complete_order`, and the record O(…) of dropped terms."""

import math
import warnings

import numpy as np
import pytest
from numpy.polynomial import Chebyshev, Polynomial

from spinspec import (
    Basis, Coeff, O, Orientation, Re, SignalModel, Sky, SkyStats, cis, conj, cos, eb_spectra, eth, eth_bar, map_make, phase, phi,
    pi, power_spectrum, psi,
)
from test_compact import (
    A, VALUES, Delta, by_hand, c, check_latex, chi, eps, g1, g2, h, hwp, ideal, pointing, random_scan, rho, simple,
    synchronous, turned,
)
from test_mask import W, V, check_decoupled, full_sky  # noqa: F401
from test_numeric import LMAX

T, P = Sky("T", 0, real=True), Sky("P", 2)
e = Coeff("e", real=True, ell=True)      # a small quantity that depends on ℓ (such as a beam difference)
FULL = SkyStats(nonzero=["TB", "EB"])
SMALL = {"g[1]": 0.1, "rho": 0.12, "Delta": 0.08, "eps": 0.15, "c": 0.1 - 0.07j}


# ---------------------------------------------------------------- values


def taylor(f, highest=2, degree=9):
    """Coefficients 0 to `highest` of f(ε) expanded in ε. f is computed without using orders."""
    x = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    values = np.array([f(v) for v in x])
    fits = [Chebyshev.fit(x, y, degree, domain=[-1, 1]).convert(kind=Polynomial).coef for y in values.T]
    return np.array([np.pad(p, (0, degree))[:highest + 1] for p in fits]).T


def with_beam(order=1):
    """A signal in which an angle, an offset and an ℓ-dependent quantity are all small."""
    d = ((1 + e) * T + Re((1 + e) * P * cis(-2 * (psi + Delta)))).displace(rho, psi + chi, order)
    return 2 * d.project(h, 2), d.project(h)


def with_gain():
    """Offsets to second order. The factors of ℓ from the derivatives differ between the orders."""
    d = (1 + g1) * ideal.displace(rho, psi, 2)
    return 2 * d.project(h, 2), None


@pytest.mark.filterwarnings("ignore:the terms of order")
@pytest.mark.parametrize("case, small", [
    (with_beam, (rho, Delta, e)), (with_gain, (g1, rho)), (simple, (g1,)), (by_hand, (rho, Delta, eps, c)), (hwp, (eps, g1)),
    (synchronous, (eps,)),
], ids=lambda x: getattr(x, "__name__", ""))
def test_each_order_is_the_taylor_coefficient(case, small, sphere, random_alm, rng, sky):
    """The full formula, expanded in ε, against the values of `order` and `truncate`."""
    sky = {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}
    pol, temp = case()
    alm, *_ = random_scan((pol, temp), sphere, random_alm)
    names = {x.name for x in small}
    values = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1), "e": rng.uniform(-0.1, 0.1, LMAX + 1)}
    values.update({k: x for k, x in SMALL.items() if k in names})
    at = lambda size: {k: x * size if k in names else x for k, x in values.items()}
    spectra = {**eb_spectra(pol, temp, FULL), "P T": power_spectrum(pol, pol if temp is None else temp, FULL)}
    for name, cl in spectra.items():
        want = taylor(lambda size: cl.evaluate(3, at(size), sky, alm))
        assert np.abs(want[1:]).max() > 1e-4, name
        got = [cl.order(k, *small).evaluate(3, values, sky, alm) for k in range(3)]
        np.testing.assert_allclose(got, want, atol=1e-10 * np.abs(want).max(), err_msg=name)
        np.testing.assert_allclose(cl.truncate(2, *small).evaluate(3, values, sky, alm), sum(want),
                                   atol=1e-10 * np.abs(want).max(), err_msg=name)


@pytest.mark.parametrize("n, case, small", [(2, pointing, (rho, Delta)), (1, by_hand, (rho, Delta, eps)), (2, simple, (g1,))],
                         ids=lambda x: getattr(x, "__name__", ""))
def test_short_form_of_a_truncated_spectrum(n, case, small, sphere, random_alm, rng, sky):
    """Values read back from the LaTeX of `compact()` of the cut formula."""
    cl = {k: x.truncate(n, *small) for k, x in eb_spectra(*case(), FULL).items()}
    check_latex(cl, True, sphere, random_alm, rng, sky)


def test_decoupled_form_of_a_truncated_spectrum(sphere, random_alm, rng, full_sky):  # noqa: F811
    pol, temp = with_beam()
    BB = eb_spectra(W * pol, V * temp, FULL)["BB"].truncate(1, rho, Delta, e).decouple()
    assert BB.direct == eb_spectra(pol, temp, FULL)["BB"].truncate(1, rho, Delta, e).direct != {}
    with pytest.raises(ValueError, match="before decouple"):
        BB.rest["BB"].truncate(1, rho)
    pol, temp = simple()
    cl = {k: x.truncate(1, g1) for k, x in eb_spectra(W * phase(-2, Delta) * pol, V * temp, FULL).items()}
    check_decoupled(cl, sphere, random_alm, rng, full_sky)


def test_two_maps(sphere, random_alm, rng, sky):
    """Cross spectra of two maps. The small quantities may be in either map."""
    (p1, t1), (p2, t2) = ((2 * (d := (1 + g) * ideal.rotate(-Delta)).project(x, 2), d.project(x))
                          for g, x in ((g1, h), (g2, Orientation("h", det=2))))
    alm, *_ = random_scan((p1, t1, p2, t2), sphere, random_alm)
    small = {"g[1]": 0.1, "g[2]": -0.07}
    for name, cl in eb_spectra(p1, t1, other=(p2, t2)).items():
        want = taylor(lambda size: cl.evaluate(3, {**VALUES, **{k: x * size for k, x in small.items()}}, sky, alm))
        got = [cl.order(k, g1, g2).evaluate(3, {**VALUES, **small}, sky, alm) for k in range(3)]
        np.testing.assert_allclose(got, want, atol=1e-11 * np.abs(want).max(), err_msg=name)
        cl.order(1, g1, g2).compact()


# ---------------------------------------------------------------- up to which order it is complete


def pair(d1, d2):
    return 2 * ((d1 - d2) / 2).project(h, 2)


r1, r2 = (Coeff("rho", real=True, det=i) for i in (1, 2))
only_t = T + 0 * P * cis(-2 * psi)
MODELS = {  # name: (function giving P̂ expanded to order n, small quantities, complete order for n = 1)
    "one detector": (lambda n: 2 * ideal.displace(rho, psi + chi, n).project(h, 2), (rho,), 1),
    "with a gain": (lambda n: 2 * ((1 + g1) * ideal.displace(rho, psi + chi, n)).project(h, 2), (rho, g1), 1),
    "map making": (lambda n: map_make((h, ideal.displace(rho, psi + chi, n)), Basis.iqu()).P, (rho,), 1),
    "pair": (lambda n: pair(ideal.displace(r1, psi + chi, n), turned.displace(r2, psi + chi, n)), (r1, r2), 1),
    # the terms of order 0 cancel, so products of two first-order terms are complete
    "pair, T only": (lambda n: pair(only_t.displace(r1, psi + chi, n), only_t.displace(r2, psi + chi, n)), (r1, r2), 2),
}


@pytest.mark.parametrize("name", MODELS)
def test_complete_order(name):
    """Against a signal expanded to higher order: the orders said to be complete agree, and the next one does not."""
    model, small, through = MODELS[name]
    low, high = (eb_spectra(model(n))["BB"] for n in (1, 3))
    assert low.complete_order(*small) == through and high.complete_order(*small) == through + 2
    for k in range(through + 1):
        assert low.order(k, *small).latex() == high.order(k, *small).latex()
    with pytest.warns(UserWarning, match=f"order {through + 1} in .* may be incomplete.* up to {through} are"):
        assert low.order(through + 1, *small).latex() != high.order(through + 1, *small).latex()
    assert low.truncate(through, *small).latex() == high.truncate(through, *small).latex()


def test_the_record_survives_every_operation():
    """The record of a cut survives sums, products, rotations, conjugates, averages and map-making, even if all terms cancel."""
    d = ideal.displace(rho, psi + chi)
    for x in (d + A * cos(4 * phi), 1 - d, 2 * d, d / 3, d * cos(4 * phi), d.rotate(Delta), d.conj(), d.shift_hwp(eps * cos(phi)),
              d._each(eth), d - d + ideal, d.displace(g1, psi, 3), SignalModel({(0, 0): T + O(rho**2), (2, 0): P / 2})):
        assert rho.name in {s.name for o in x.omitted for s in o.free_symbols}
    for x in (d.project(h), d.project(h, 2), d.component(2), d.component(5), conj(d.project(h, 2)), eth(d.component(0)),
              map_make((h, d), Basis.iqu()).T, map_make([(h, d), (h.rotate(pi / 2), turned)], Basis.qu(), difference=True).P,
              g1 * d.component(2) / 2, d.component(2) + P, P - d.component(2)):
        assert x.complete_order(rho) == 1, x
    assert SignalModel({(0, 0): T, (2, 0): P / 2}).omitted == frozenset()
    assert ideal.project(h, 2).omitted == frozenset() == d.displace(0.1, psi).project(h).omitted - d.omitted


def test_expansion_written_by_hand():
    """Add O(…) to a signal expanded by hand. Neither the values nor the LaTeX change."""
    u = rho * phase(-1, chi)
    d = ideal - u / 2 * eth(ideal) * cis(-psi) - conj(u) / 2 * eth_bar(ideal) * cis(psi)
    marked = d + O(rho**2)
    assert marked == d and marked.latex() == d.latex() and marked.omitted == ideal.displace(rho, psi + chi).omitted
    before, after = (eb_spectra(2 * x.project(h, 2))["BB"] for x in (d, marked))
    assert before.latex() == after.latex()
    assert before.complete_order(rho) == math.inf and after.complete_order(rho) == 1   # without O, nothing counts as dropped
    # O of a formula of coefficients, of an ℓ-dependent coefficient, and of a number
    assert (P + O(rho * g1 + e**2)).complete_order(rho, g1, e) == 1
    assert (P + rho * P + g1 * P + O(rho * g1)).complete_order(rho) == 0    # if g1 is not counted as small, ρ g1 is of order 1
    assert (P + O(0.01)).omitted == frozenset()
    assert (P / (1 + g1 + O(g1**2))).complete_order(g1) == 1


def test_other_approximations_are_not_counted():
    """An O(…) with none of the small quantities counts as a separate approximation."""
    p = 2 * ((1 + g1) * ideal.displace(rho, psi + chi)).project(h, 2)
    BB = eb_spectra(p)["BB"]
    assert BB.complete_order(g1) == math.inf and BB.complete_order(rho) == BB.complete_order(rho, g1) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BB.truncate(2, g1), BB.truncate(1, rho).truncate(2, g1), p.truncate(2, g1), p.order(1, rho)


def test_hwp_angle_error():
    """`shift_hwp` is of first order. It also drops the product of two amplitudes."""
    a, a2 = (Coeff("a", real=True, det=i) for i in (1, 2))
    d = (T + Re(P * cis(-(2 * psi + 4 * phi)))).shift_hwp(a * cos(2 * phi) + a2 * cos(4 * phi))
    m = map_make((h, d), Basis.iqu(hwp=True))
    cl = eb_spectra(m.P, m.T)
    assert {cl[k].complete_order(a, a2) for k in cl} == {1}
    assert cl["BB"].complete_order(a) == 0


# ---------------------------------------------------------------- formulas


def test_truncated_expressions():
    p = (1 + g1) * phase(-2, Delta) * P + g1**2 * h(2) * T
    assert p.truncate(1, g1, Delta) == (1 + g1 - 2j * Delta) * P
    assert p.order(2, g1, Delta) == (-2 * Delta**2 - 2j * g1 * Delta) * P + g1**2 * h(2) * T
    assert p.truncate(1, g1) == (1 + g1) * phase(-2, Delta) * P
    # dropped terms are recorded, too. If nothing is dropped, there is no record
    assert p.truncate(1, g1, Delta).complete_order(g1, Delta) == p.truncate(1, g1, Delta).complete_order(g1) + 1 == 1
    assert ((1 + g1) * P).truncate(1, g1).complete_order(g1) == math.inf
    assert (e * g1 * P + e * P).truncate(1, g1, e) == e * P


def test_latex():
    BB = eb_spectra(phase(-2, Delta) * P)["BB"]
    assert BB.truncate(2, Delta).latex(multiline=False) == (
        r"C_{\ell}^{\hat{B}\hat{B}} = 4 \Delta^{2}\, C_{\ell}^{E E} + \left(1 - 4 \Delta^{2}\right)\, C_{\ell}^{B B}")
    assert BB.order(1, Delta).latex().endswith("= 0")
    # terms that differ only in ℓ-dependent factors are combined
    BB = eb_spectra(2 * ideal.displace(rho, psi + chi, 2).project(h, 2))["BB"].truncate(2, rho).latex()
    assert r"&= \left[ 1 - \frac{\rho^{2}}{2}\, \left(\ell(\ell+1) - 4\right) \right]\, C_{\ell}^{B B}" in BB
    assert r"\left[ 1 - \frac{\rho^{2}}{2}\, \ell_2(\ell_2+1) \right]\, C_{\ell_2}^{T T}" in BB


def test_different_orders_for_different_quantities():
    p = (1 + g1) * phase(-2, Delta) * P
    EB = eb_spectra(p)["EB"]
    cut = EB.truncate(1, Delta).truncate(1, g1)
    assert cut.latex(multiline=False) == (
        r"C_{\ell}^{\hat{E}\hat{B}} = -2 \Delta \left(2 g^{(1)} + 1\right)\, C_{\ell}^{E E} "
        r"+ 2 \Delta \left(2 g^{(1)} + 1\right)\, C_{\ell}^{B B}")
    assert EB.truncate(1, Delta, g1).latex(multiline=False) == (
        r"C_{\ell}^{\hat{E}\hat{B}} = -2 \Delta\, C_{\ell}^{E E} + 2 \Delta\, C_{\ell}^{B B}")
    assert cut.order(1, g1).direct == EB.order(1, Delta).order(1, g1).direct


def test_inputs_of_a_truncated_spectrum():
    """Only what the remaining terms need is asked for, and only correlations that affect them are checked."""
    BB = eb_spectra(phase(-2, Delta) * P + g1 * h(2) * T)["BB"]
    first = BB.truncate(1, Delta, g1)
    assert set(BB.required_inputs().sky) == {("E", "E"), ("B", "B"), ("T", "T")}
    assert first.required_inputs().sky == (("B", "B"),) and first.required_inputs().coeffs == first.required_inputs().maps == ()
    assert BB.truncate(0, Delta, g1).neglected == frozenset()
    assert first.neglected == {frozenset("EB")}


def test_small_angle_in_the_kernels():
    """`truncate` works with small quantities in the definition of K. Extracting a single order does not."""
    m = map_make([(h, (1 + g1) * ideal), (h.rotate(pi / 2 + Delta), ideal)], Basis.iqu())
    BB = eb_spectra(m.P)["BB"]
    assert BB.truncate(1, g1, Delta).terms and BB.order(1, g1).cuts and m.P.truncate(0, g1, Delta) == P
    for x in (BB, m.P):
        with pytest.raises(ValueError, match="definition of K contains a small quantity"):
            x.order(1, g1, Delta)


def test_errors():
    BB = eb_spectra(2 * ((1 + g1) * ideal).project(h, 2))["BB"]
    for x in (BB, (1 + g1) * P):
        for f in (x.truncate, x.order, lambda _, *small: x.complete_order(*small)):
            with pytest.raises(TypeError, match="name the small quantities"):
                f(1)
            for bad in ("g", 0.1, 2 * g1, T, h(2), ideal):
                with pytest.raises(TypeError, match="Coeff"):
                    f(1, bad)
            with pytest.raises(ValueError, match="does not appear in the expression"):
                f(1, g2)
            with pytest.raises(ValueError, match="different definitions"):
                f(1, Coeff("g", det=1))
        for f in (x.truncate, x.order):
            for bad in (-1, 1.0, "1", True, None):
                with pytest.raises(ValueError, match="non-negative integer"):
                    f(bad, g1)
    with pytest.raises(ValueError, match="divided by a small quantity"):
        eb_spectra(P / g1)["BB"].truncate(1, g1)
    for bad in (T, h(2), "rho", ideal):
        with pytest.raises(TypeError, match="size of the dropped terms"):
            O(bad)
