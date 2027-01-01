"""Kinds of symbols, spin checks, sums, products, conjugates, and the standard form."""

import pytest
import sympy as sp

from latex_value import Reader
from spinspec import Coeff, Orientation, Scan, Sky, SpinError, conj, phase, pi, power_spectrum
from spinspec.render import tidy

T, P = Sky("T", 0, real=True), Sky("P", 2)
g, h = Coeff("g"), Orientation("h")


def test_spin_of_products_and_conjugates():
    assert (h(2) * T).spin == 2
    assert (h(4) * conj(P)).spin == 2
    assert conj(h(2) * P).spin == -4
    assert (g * P).spin == 2


def test_adding_different_spins_is_an_error():
    for bad in (lambda: P + T, lambda: P - h(4) * T, lambda: P + conj(P), lambda: h(2) + 1):
        with pytest.raises(SpinError):
            bad()


def test_error_message_names_the_terms():
    with pytest.raises(SpinError, match=r"\[spin 2\] P .*\[spin 0\] T"):
        P + T


def test_real_fields_have_spin_zero():
    with pytest.raises(SpinError):
        Sky("X", 2, real=True)


def test_conjugation():
    assert conj(T) == T
    assert conj(conj(P)) == P
    assert conj(P) != P
    assert h(-2) == conj(h(2))
    assert h(0) == 1
    assert conj(g * h(2) * T) == conj(g) * h(-2) * T


def test_normal_form_collects_terms():
    a, b = Coeff("a", real=True), Coeff("b", real=True)
    x = a * h(2) * T - b * h(2) * T + P
    assert len(x.terms) == 2
    assert x == P + (a - b) * T * h(2)
    assert (x - x).terms == {}
    assert (h(2) + h(4) * h(-2)) * (T + 0) == h(2) * T + h(4) * conj(h(2)) * T


def test_phase():
    d = Coeff("Delta", real=True)
    assert phase(-2, d) * phase(2, d) == 1
    assert conj(phase(-2, d) * P) == phase(2, d) * conj(P)
    with pytest.raises(ValueError):
        phase(2, g)


def test_product_of_two_sky_fields_is_an_error():
    with pytest.raises(ValueError, match="products of sky fields"):
        T * P


def test_ell_dependent_coefficients_act_on_the_sky():
    b = Coeff("b", ell=True, real=True)
    assert (h(2) * (b * T)).spin == 2
    with pytest.raises(ValueError, match="onto the sky field"):
        b * (h(2) * T)
    with pytest.raises(ValueError, match="onto the sky field"):
        b * h(2) * T


def test_one_name_has_one_meaning():
    with pytest.raises(ValueError, match="different definitions"):
        power_spectrum(Scan("W", 2) * T + Scan("W", 4) * conj(P))
    with pytest.raises(ValueError, match="different definitions"):
        Coeff("g", real=True) + Coeff("g")


def test_hwp_label_does_not_change_the_spin():
    assert h(2, 4).spin == 2
    assert h(0, 4).spin == 0
    assert h(-2, -4) == conj(h(2, 4))
    assert h(2, 4) != h(2)


def test_detector_index_and_latex():
    h1, g1 = Orientation("h", det=1), Coeff("g", det=1)
    assert (g1 * h1(2) * T).latex() == r"g^{(1)}\, {}_{2,0}\tilde{h}^{(1)}\, T"
    assert conj(h1(2)).latex() == r"{}_{-2,0}\tilde{h}^{(1)}"
    assert Scan("h2", 2, latex=r"{}_{2}h").latex() == "{}_{2}h"
    assert h1(2) != h(2)


def test_right_angles_leave_the_phase():
    """Multiples of 90° become ±1, ±i, so no phase like e^{i(-χ + π/2)} is left. Other angles stay a single phase."""
    x = Coeff("x", real=True)
    assert (phase(1, pi / 2 - x) * P).latex() == r"i e^{- i x}\, P"
    assert r"\pi" not in ((phase(1, pi / 2 - x) + x * phase(1, x + pi / 2) + x) * P).latex()
    assert (phase(2, x - pi / 2) * P).latex() == r"-e^{2 i x}\, P"
    assert (phase(2, x + pi / 3) * P).latex() == r"e^{2 i \left(x + \frac{\pi}{3}\right)}\, P"


@pytest.mark.parametrize("n", [3, 5, 6, 7])
def test_sums_of_equally_spaced_phases_vanish(n):
    """Sums that are 0, though not obviously after expanding. None is left, even with a coefficient or if only a part is 0."""
    x = Coeff("x", real=True)
    total = sum(phase(2, i * pi / n) for i in range(n))
    assert not total.terms and not ((1 + g) * total * h(2) * T).terms
    (c,) = ((x * phase(2, pi / n) + total) * T).terms.values()
    assert sp.expand(c - (x * phase(2, pi / n)).terms[(), None, 1]) == 0
    almost = sum(phase(2, i * pi / n) for i in range(n - 1))   # with one missing, the sum remains
    assert (almost + phase(2, -pi / n)).terms == {} and almost.terms
    assert (1e-30 * almost).terms and not (1e30 * total).terms  # whatever the units
    assert (1e-12 * (phase(2, 1.5707963267948966) + 1)).terms   # a number merely close to 90° does not count as 0


w = sp.exp(sp.I * sp.pi / 3)
X, Y = sp.symbols("x y", real=True)


@pytest.mark.parametrize("c, latex", [
    ((5 + 2 * w**2 + 2 * w**-2) / 9, r"\frac{1}{3}"),                 # numbers that add up to something simple are combined
    (X**2 + 2 * X + X * w**2 + X * w**-2, r"x \left(x + 1\right)"),
    (X + Y * w**2, r"\left(x + e^{\frac{2 i \pi}{3}} y\right)"),      # otherwise, the phase is kept
    (sp.Integer(-1) ** sp.Rational(1, 3), r"e^{\frac{i \pi}{3}}"),     # no cube root sign that could be read as -1
    (X * (w**2 + w**-2) + Y * (2 + w**2), r"-\left(x - 2 y - e^{\frac{2 i \pi}{3}} y\right)"),
    (2 - sp.Integer(-1) ** sp.Rational(1, 3), None),
    ((1 + X) * w + sp.exp(sp.I * (Y + sp.pi / 3)), None),
])
def test_numbers_with_a_phase(c, latex):
    text = (as_coefficient(c) * T).latex()
    assert latex is None or text == latex + r"\, T"
    assert r"\sqrt[" not in text and r"\left(-1\right)^" not in text
    at = {X: 0.7, Y: -0.4}
    assert complex(tidy(c).subs(at)) == pytest.approx(complex(c.subs(at)), abs=1e-14)
    read = Reader({"x": 0.7, "y": -0.4}, None, None).read("c = " + text.removesuffix(r"\, T"))({})
    assert read == pytest.approx(complex(c.subs(at)), abs=1e-14)


def as_coefficient(c):
    from spinspec.algebra import Expr

    return Expr({((), None, sp.Integer(1)): c}, {s: (str(s), str(s), False) for s in (X, Y)})
