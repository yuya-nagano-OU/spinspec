"""The first example of the README and the guide to extending spinspec work as written."""

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
TEXT = (ROOT / "EXTENDING.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("source", ["README.md", "examples/tutorial.ipynb"])
def test_first_example(source, monkeypatch):
    """The first example alone goes as far as an array of the BB from a polarization angle error."""
    text = (ROOT / source).read_text(encoding="utf-8")
    if source.endswith(".ipynb"):
        cell = next(c for c in json.loads(text)["cells"] if c["cell_type"] == "code")
        code = "".join(cell["source"])
        monkeypatch.setattr(sys, "path", sys.path.copy())
    else:
        code = re.search(r"^```python\n(.*?)^```", text, re.S | re.M)[1]
    env = {}
    exec(compile(code, source, "exec"), env)
    np.testing.assert_allclose(env["cl"], np.array([0, 0, 1, 1, 1]) * np.sin(np.deg2rad(2))**2)
    assert not env["bb"].required_inputs().maps


@pytest.fixture(scope="module")
def run():
    """Run the python code blocks from the top: (variables, what was printed)."""
    names, shown = {}, []
    names["print"] = lambda *x: shown.append(" ".join(map(str, x)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for block in re.finditer(r"^```python\n(.*?)^```", TEXT, re.S | re.M):
            line = TEXT[: block.start(1)].count("\n")
            exec(compile("\n" * line + block[1], str(ROOT / "EXTENDING.md"), "exec"), names)
    return names, shown


def test_results_written_in_the_guide(run):
    names, shown = run
    assert shown[0].startswith(r"P + e e^{- 2 i \chi}\, \eth^{2} T")
    assert r"e^{2} \sin^{2}{\left(2 \chi \right)}\, (\ell-1)\ell(\ell+1)(\ell+2)\, C_{\ell}^{T T}" in shown[1]
    assert shown[2] == "1" and shown[3] == r"C_{\ell}^{\hat{B}\hat{B}} = \left(2 g + 1\right)\, C_{\ell}^{B B}"
    assert shown[4].count("C_") == 3 and r"C_{\ell}^{B_{\mathrm{dust}} B_{\mathrm{dust}}}" in shown[4]
    assert names["both"] != names["ideal"]


def test_orders_in_the_readme(run):
    """The example in "Cutting a formula at an order" of the README. The numbers of terms are as written, too."""
    from spinspec import Coeff

    text = (ROOT / "README.md").read_text(encoding="utf-8").split("## Cutting a formula at an order")[1]
    lines = re.search(r"^```python\n(.*?)^```", text, re.S | re.M)[1].splitlines()
    names = {**run[0], "rho": Coeff("rho", real=True), "chi": Coeff("chi", real=True)}
    exec("\n".join(x for x in lines if "=" in x.split("#")[0] and not x.startswith("BB.")), names)
    through, second, first, mixed = (eval(x, names) for x in lines if x.startswith("BB."))
    assert through == 2 and "2:" in next(x for x in lines if "complete_order" in x)
    assert len(names["BB"].terms) == 73 and len(second.terms) == 43 and len(mixed.terms) < 73
    assert first.latex() == r"C_{\ell}^{\hat{B}\hat{B}} = 2 g\, C_{\ell}^{B B}"


def test_own_numbers_equal_evaluate(run):
    """The calculation of section 7 agrees with `evaluate`."""
    names, _ = run
    rng = np.random.default_rng(3)
    a = np.zeros((5, 9), complex)
    for l in range(2, 5):
        a[l, 4 - l:5 + l] = rng.normal(size=2 * l + 1) + 1j * rng.normal(size=2 * l + 1)
    from spinspec.numeric import conjugate_alm, cross_spectrum

    alm = {(("X", False),): a, (("X", True),): conjugate_alm(a, 2)}
    tt = rng.uniform(1, 2, 4)
    cl = lambda t: cross_spectrum(*(alm[tuple((f.name, f.conj) for f in x)] for x in t.scan))
    got = sum(names["coupled_term"](t, {"g": 0.1}, cl(t), {("T", "T"): tt}, 3) for t in names["leak"].terms)
    want = names["leak"].evaluate(3, {"g": 0.1}, {"TT": tt}, {"X": a})
    assert np.abs(want).max() > 1e-4
    np.testing.assert_allclose(got, want, atol=1e-15)


def test_own_numbers_with_coefficients_in_the_weights(run):
    """It also agrees if coefficients enter the weights (offsets to second order, ℓ-dependent coefficients)."""
    from spinspec import Coeff, Orientation, Sky, cis, conj, eb_spectra, psi
    from spinspec.numeric import conjugate_alm, cross_spectrum

    T, P = Sky("T", 0, real=True), Sky("P", 2)
    rho, b = Coeff("rho", real=True), Coeff("b", real=True, ell=True)
    d = (b * T + P / 2 * cis(-2 * psi) + conj(P) / 2 * cis(2 * psi)).displace(rho, psi, order=2)
    bb = eb_spectra(2 * d.project(Orientation(), 2))["BB"]
    terms = [t for t in bb.terms if t.kind == "coupled"]
    weights = [str(w) for t in terms for w in t.sky.values()]
    assert any("rho" in w for w in weights) and any("b(ell)" in w for w in weights)

    rng, spins = np.random.default_rng(4), {f.name: f.atom.spin for t in terms for x in t.scan for f in x}
    scan = {}
    for name, s in spins.items():
        a = scan[name] = np.zeros((4, 7), complex)
        for l in range(abs(s), 4):
            a[l, 3 - l:4 + l] = rng.normal(size=2 * l + 1) + 1j * rng.normal(size=2 * l + 1)
    sky = {k: rng.uniform(1, 2, 4) for k in ("TT", "TE", "EE", "BB")}
    coeffs = {"rho": 0.3, "b": np.array([1, 0.9, 0.7, 0.4])}
    alm = lambda f: conjugate_alm(scan[f.name], f.atom.spin) if f.conj else scan[f.name]
    cl = lambda t: cross_spectrum(*(alm(f) for (f,) in t.scan))
    got = sum(run[0]["coupled_term"](t, coeffs, cl(t), {k: sky["".join(k)] for k in t.sky}, 3) for t in terms)
    value = lambda x: bb.evaluate(3, coeffs, sky, x)
    want = value(scan) - value({k: 0 * a for k, a in scan.items()})  # subtract the uncoupled terms
    assert np.abs(want).max() > 1
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-13 * np.abs(want).max())


def test_other_languages():
    """SymPy can turn the coefficients and weights into formulas of other languages."""
    import sympy as sp

    from spinspec import Coeff, Scan, Sky, eth, power_spectrum

    b, X, T = Coeff("b", real=True, ell=True), Scan("X", 2), Sky("T", 0, real=True)
    (t,) = power_spectrum(Coeff("g", real=True, det=1) * X * (b * eth(T))).terms
    (weight,) = t.sky.values()
    assert sp.julia_code(t.coef) == "g[1] .^ 2"
    assert sp.julia_code(weight, user_functions={"b": "b"}) == "ell .* (ell + 1) .* b(ell) .^ 2"


def test_links():
    for target in re.findall(r"\]\(([^)#]+)\)", TEXT) + re.findall(r"`(tests/\w+\.py)`", TEXT):
        assert (ROOT / target).exists(), target
    for name in re.findall(r"`(\w+\.py)`", TEXT):
        assert (ROOT / "spinspec" / name).exists(), name
