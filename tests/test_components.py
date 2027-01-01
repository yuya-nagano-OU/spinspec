"""Names, notation and parity of sky components, and which of them are correlated (`SkyStats`)."""

import re
import warnings

import numpy as np
import pytest

from spinspec import Coeff, Mask, Scan, Sky, SkyStats, conj, eb_spectra, power_spectrum
from test_compact import LMAX, P, T, U, V, VALUES, eps, random_scan, reader
from test_cross import with_latex
from test_mask import value


def components(x):
    (_, sky, _), = x.terms
    return {c.name: (c.latex, c.odd) for c in sky.components}


# ---------------------------------------------------------------- names and notation


@pytest.mark.parametrize("field, want", [
    (Sky("P", 2), {"E": "E", "B": "B"}),
    (Sky("P", 2, latex=r"\mathcal{P}"), {"E": "E", "B": "B"}),
    (Sky("P_dust", 2), {"E_dust": r"E_{\mathrm{dust}}", "B_dust": r"B_{\mathrm{dust}}"}),
    (Sky("P_dust", 2, latex="P^{d}"), {"E_dust": "E^{d}", "B_dust": "B^{d}"}),
    (Sky("P_dust_100", 2), {"E_dust_100": r"E_{\mathrm{dust},100}", "B_dust_100": r"B_{\mathrm{dust},100}"}),
    (Sky("Pd", 2), {"E_Pd": "E_{Pd}", "B_Pd": "B_{Pd}"}),
    (Sky("v", 1, latex=r"\vec{v}"), {"E_v": r"E_{\vec{v}}", "B_v": r"B_{\vec{v}}"}),
    (Sky("T_dust", 0, real=True), {"T_dust": r"T_{\mathrm{dust}}"}),
    (Sky("alpha", 0, real=True, latex=r"\alpha"), {"alpha": r"\alpha"}),
    (Sky("D", 2, response={"E_d": -1, "B_d": -1j}), {"E_d": "E_{d}", "B_d": "B_{d}"}),
])
def test_names_of_components(field, want):
    assert {k: x[0] for k, x in components(field).items()} == want


def double_script(text):
    """Does one symbol have two _ or two ^? (LaTeX would give a "Double subscript" or "Double superscript" error.)"""
    old = None
    while old != text:  # check the innermost { } first, and replace them by #
        for inner in (re.findall(r"\{([^{}]*)\}", text) or [text]):
            for mark, other in ("_^", "^_"):
                mark, other = re.escape(mark), re.escape(other)
                if re.search(rf"{mark}\s*(\\\w+|[^\\])\s*({other}\s*(\\\w+|[^\\])\s*)?{mark}", inner):
                    return True
        old, text = text, re.sub(r"\{[^{}]*\}", "#", text)
    return False


def test_default_latex_never_has_two_subscripts():
    """Names with _ also compile in LaTeX."""
    assert all(map(double_script, ("a_b_c", "P_{x}^{*}_{y}", "x^{F'^{a}^{b}}"))) and not double_script("{b_{x,y}}_{\\ell}^{2} g_{a}^{2}")
    D, g, b = Sky("P_dust", 2), Coeff("g_a", real=True), Coeff("b_x_y", real=True, ell=True)
    x = P + g * (b * D) + Scan("U_1", 0) * D + Scan("X_a", 2) * T
    texts = [x.latex(), g.latex(), b.latex(), Coeff("g_a", det=1).latex(), Mask("W_1").latex(), conj(D).latex()]
    for s in eb_spectra(x).values():
        texts += [s.latex(), s.latex(expand=True), s.compact().latex(), *s.compact().definitions()]
    for text in texts:
        assert not double_script(text), text
    assert b.latex() == r"{b_{x,y}}_{\ell}"


# ---------------------------------------------------------------- parity


def test_parity_does_not_depend_on_the_name():
    assert not any(odd for name in ("Beta", "B_x", "Bx") for _, odd in components(Sky(name, 0, real=True)).values())
    assert {k: odd for k, (_, odd) in components(Sky("P_dust", 2)).items()} == {"E_dust": False, "B_dust": True}
    assert {k: odd for k, (_, odd) in components(Sky("D", 2, response={"x": -1, "y": -1j})).items()} == {"x": False, "y": True}
    assert {k: odd for k, (_, odd) in components(Sky("D", 2, odd="E_D")).items()} == {"E_D": True, "B_D": False}
    assert components(Sky("B", 0, real=True))["B"][1]  # the meaning of T, E, B is fixed


def test_circular_polarization_correlates_only_with_B():
    v = Sky("V_sky", 0, real=True, odd=True)
    names = lambda x, y: set(power_spectrum(x, y).pieces[0].a.sky.response) if power_spectrum(x, y).pieces else set()
    assert not names(T, v) and names(v, v) == {"V_sky"}
    BB = eb_spectra(P + V * P + U * U * v)
    pairs = lambda s: {k for t in s.terms for k in t.sky}
    assert ("B", "V_sky") in pairs(BB["BB"]) and ("E", "V_sky") not in pairs(BB["BB"]) | pairs(BB["EE"])


def test_parity_errors():
    with pytest.raises(ValueError, match="does not fix the parity"):
        Sky("D", 2, response={"x": 1 + 1j})
    assert components(Sky("D", 2, response={"x": 1 + 1j}, odd=False)) == {"x": ("x", False)}
    with pytest.raises(ValueError, match="B_dsut"):
        Sky("P_dust", 2, odd=["B_dsut"])
    with pytest.raises(ValueError, match="disagree on the parity"):
        power_spectrum(P, Sky("X", 0, real=True, response={"B": 1}, odd=False))


# ---------------------------------------------------------------- choosing the correlations


def test_misspelled_component_is_reported():
    D = Sky("P_dust", 2)
    with pytest.warns(UserWarning, match=r"B_dsut.*E, B, B_dust, E_dust") as seen:
        eb_spectra(P + D, stats=SkyStats(zero=[("B", "B_dsut")]))
    assert len(seen) == 1 and seen[0].filename == __file__
    with pytest.warns(UserWarning, match="B_dsut"):
        power_spectrum(P + D, stats=SkyStats(nonzero=[("E", "B_dsut")]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eb_spectra(P + D, stats=SkyStats(zero=[("B", "B_dust")]))
        eb_spectra(P, stats=SkyStats(nonzero=["TB", "EB"]))  # T, E, B need not be in the expression


@pytest.mark.parametrize("given", ["B", ("B", "B_dust"), [("E", "B", "T")], ["EE_dust"], [("E", 1)]])
def test_pairs_must_be_pairs(given):
    with pytest.raises(ValueError, match="must list pairs of components"):
        SkyStats(zero=given)


def test_more_errors_of_stats():
    with pytest.raises(ValueError, match="component with itself"):
        SkyStats(zero=["BB"])
    with pytest.raises(ValueError, match="both zero and nonzero"):
        SkyStats(zero=["TE"], nonzero=["ET"])
    assert SkyStats(zero="TE").zero == SkyStats(zero=["ET"]).zero


# ---------------------------------------------------------------- values


def test_value_of_the_latex_with_a_foreground(sphere, random_alm, rng):
    """With a foreground, the short form and the expanded form read back from LaTeX agree with `evaluate`."""
    D, lmax = Sky("P_dust", 2, latex="P^{d}"), 3
    stats = SkyStats(zero=[("B", "B_dust")])
    pol = P + D + eps * U * U * T + V * D
    sky = {k: rng.uniform(1, 2, LMAX + 1) for k in ("TT", "EE", "BB", "TE", "E_dustE_dust", "B_dustB_dust", "EE_dust", "TE_dust")}
    alm, grid, names = random_scan([pol], sphere, random_alm)
    for name, s in eb_spectra(pol, stats=stats).items():
        want = s.evaluate(lmax, VALUES, sky, alm).real
        f = reader(s.compact().fields, sphere, grid, names, with_latex(sky, s.components)).read(s.compact().latex())
        np.testing.assert_allclose(value(f, 2, lmax), want, atol=1e-11 * np.abs(want).max(), err_msg=name)
        with pytest.raises(ValueError, match="without this correlation"):
            s.evaluate(lmax, VALUES, {**sky, "BB_dust": sky["BB"]}, alm)
    uniform = eb_spectra(P + D, stats=stats)["BB"]
    assert uniform.latex(multiline=False) == r"C_{\ell}^{\hat{B}\hat{B}} = C_{\ell}^{B B} + C_{\ell}^{B^{d} B^{d}}"
