"""Masks: the short form, mixing matrices, and formulas for the recovered original C_ℓ.

Every formula is checked with values read back from its LaTeX output.
"""

import re

import numpy as np
import pytest

from direct import direct_cl
from spinspec import (
    Basis, Coeff, Mask, Orientation, Scan, Sky, SkyStats, cis, conj, eb_spectra, eth, map_make, mixing_matrix, phase, pi,
    power_spectrum, psi,
)
from test_compact import LATEX, VALUES, Delta, P, T, g1, g2, pointing, random_scan, reader, synchronous
from test_numeric import LMAX

W, V = Mask("W"), Mask("V")
h = Orientation("h")
ideal = T + P / 2 * cis(-2 * psi) + conj(P) / 2 * cis(2 * psi)
FULL = SkyStats(nonzero=["TB", "EB"])


def pair():
    """An orthogonal pair with gain mismatch. A polarization angle error gives EB as well."""
    d = ideal.rotate(-Delta)
    m = map_make([(h, (1 + g1) * d), (h.rotate(pi / 2), (1 + g2) * d)], Basis.iqu())
    return m.P, m.T


def uniform():
    """No scan field other than the mask, and a coefficient that depends on ℓ."""
    b = Coeff("b", real=True, ell=True)
    return (1 + g1) * phase(-2, Delta) * (b * P), (1 + g2) * T


CASES = [pair, pointing, synchronous, uniform]


@pytest.fixture()
def full_sky(sky, rng):
    return {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}


def spectra(case, masks, stats=FULL):
    pol, temp = case()
    return eb_spectra(masks[0] * pol, masks[1] * temp, stats)


def value(f, lmin, lmax):
    return np.array([f({r"\ell": l}) if l >= lmin else 0 for l in range(lmax + 1)])


def matrices(definitions, read, lmax=LMAX):
    """{("BB", "EE"): M[ℓ, ℓ']} from the LaTeX of the definitions."""
    out = {}
    for text in definitions:
        if not text.startswith("M"):
            continue
        *names, body = text.split(" = ")
        f = read.read("M = " + body)
        M = np.array([[f({r"\ell": l, r"\ell'": k}) for k in range(LMAX + 1)] for l in range(lmax + 1)])
        for name in names:
            out[re.fullmatch(r"M_\{\\ell \\ell'\}\^\{(\w\w), (\w\w)\}", name).groups()] = M
    return out


def front(d):
    """The part without M^{-1} in the formula for the recovered original C_ℓ."""
    return d.latex(multiline=False).split(r"\sum_{\ell'}")[0].rstrip().removesuffix("+")


# ---------------------------------------------------------------- values


@pytest.mark.parametrize("case, masks", [*((c, (W, V)) for c in CASES), (pair, (W, W))])  # the masks of P̂ and T̂
def test_masked_spectrum_is_mixing_matrix_times_spectrum_plus_rest(case, masks, sphere, random_alm, rng, full_sky):
    check_decoupled(spectra(case, masks), sphere, random_alm, rng, full_sky)


def check_decoupled(cl, sphere, random_alm, rng, full_sky):
    """C_ℓ of the masked map = M × (uncoupled terms without a mask) + D. Left side: `evaluate`, which agrees with integration."""
    alm, grid, names = random_scan([x for s in cl.values() for x in s.source.first], sphere, random_alm)
    coeffs, lmax = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}, 3
    left = {name: s.evaluate(lmax, coeffs, full_sky, alm) for name, s in cl.items()}
    for name, s in cl.items():
        read = lambda c: reader(c.fields, sphere, grid, names, full_sky, coeffs["b"]).read(c.latex())
        size = np.abs(left[name]).max()
        assert size > 1e-4, name
        # the short form (written with C^{WW} and C^{WE}[F])
        np.testing.assert_allclose(value(read(s.compact()), s.lmin, lmax), np.where(np.arange(lmax + 1) < s.lmin, 0, left[name]),
                                   atol=1e-11 * size, err_msg=name)
        # the formula for the recovered original C_ℓ. Its uncoupled terms are also read from its LaTeX
        d = s.decouple()
        M = matrices(d.definitions(), reader({}, sphere, grid, names), lmax)
        assert {a for a, _ in M} == set(d.mixing.related(name))
        total = value(read(d.rest[name].compact()), s.lmin, lmax) if name in d.rest else 0
        for (a, x), block in M.items():
            if a == name:
                f = reader({}, sphere, grid, names, full_sky, coeffs["b"]).read(front(cl[x].decouple()))
                total = total + block @ value(f, 0 if x == "TT" else 2, LMAX)
        np.testing.assert_allclose(total, np.where(np.arange(lmax + 1) < s.lmin, 0, left[name]), atol=1e-11 * size, err_msg=name)


def test_mixing_matrix_against_direct_integration(sphere, random_alm, full_sky):
    """For ideal maps there is no D, and C_ℓ = M C. The left side is direct integration without 3j symbols."""
    alm, grid, names = random_scan([W * V], sphere, random_alm)
    M = matrices(mixing_matrix(W, V).definitions(), reader({}, sphere, grid, names))
    assert len(M) == 8
    P_, T_ = (grid["W"], 2, {"E": -1, "B": -1j}), (grid["V"], 0, {"T": 1})
    conjugate = (grid["W"], -2, {"E": -1, "B": 1j})
    cl = lambda a, b: direct_cl(sphere, [(1, *a)], [(1, *b)], (a[1], b[1]), LMAX, full_sky, LMAX)
    pp, pc, tp = cl(P_, P_), cl(P_, conjugate), cl(T_, P_)
    want = {"TT": cl(T_, T_), "EE": (pp + pc.real) / 2, "BB": (pp - pc.real) / 2, "EB": pc.imag / 2, "TE": -tp.real, "TB": tp.imag}
    for name, w in want.items():
        got = sum(block @ full_sky[x] for (a, x), block in M.items() if a == name)
        lmin = 0 if name == "TT" else 2
        np.testing.assert_allclose(got[lmin:], w[lmin:], atol=1e-12, err_msg=name)


def test_inverse_gives_back_the_spectrum(sphere, random_alm, full_sky):
    """Read back the final formula itself, Ĉ = uncoupled terms + M^{-1} D, including the indices of [M^{-1}]."""
    cl = spectra(pair, (W, W))
    alm, grid, names = random_scan(cl["BB"].source.first, sphere, random_alm)
    alm["W"][0, LMAX] += 8  # a mask with a large mean, so that M is invertible
    grid["W"] = sphere.field(alm["W"], 0).real
    ells = np.arange(2, LMAX + 1)
    for name in ("EE", "BB", "EB", "TE", "TB"):
        d = cl[name].decouple()
        M = matrices(d.definitions(), reader({}, sphere, grid, names))
        group = d.mixing.related(name)
        full = np.block([[M.get((a, x), np.zeros((LMAX + 1,) * 2))[2:, 2:] for x in group] for a in group])
        inverse = np.linalg.inv(full).reshape(len(group), len(ells), len(group), len(ells))
        masked = {a: cl[a].evaluate(LMAX, VALUES, full_sky, alm) for a in group}
        want = sum(inverse[group.index(name), :, i] @ masked[a][2:] for i, a in enumerate(group))

        tail = d.latex(multiline=False).split(r"\sum_{\ell'}")[1]
        assert front(d).startswith(rf"\hat{{C}}_{{\ell}}^{{{name}}} = ")
        got = value(reader({}, sphere, grid, names, full_sky).read(front(d)), 2, LMAX)[2:]
        terms = re.findall(r"\\left\[ M\^\{-1\} \\right\]_\{\\ell \\ell'\}\^\{(\w\w), (\w\w)\}\\, D_\{\\ell'\}\^\{\\hat\{(\w)\}\\hat\{(\w)\}\}", tail)
        assert len(terms) == len(d.rest) > 0
        for a, x, *hats in terms:
            assert a == name and x == "".join(hats)
            D = next(t for t in d.definitions() if rf"D_{{\ell}}^{{\hat{{{x[0]}}}\hat{{{x[1]}}}}} &=" in t)
            fields = d.rest[x].compact().fields
            values = value(reader(fields, sphere, grid, names, full_sky).read(D), 2, LMAX)[2:]
            got = got + inverse[group.index(name), :, group.index(x)] @ values
        np.testing.assert_allclose(got, want, atol=1e-10 * np.abs(want).max(), err_msg=name)


# ---------------------------------------------------------------- form


J = r"\begin{pmatrix} \ell_1 & %s & \ell \\ 0 & -2 & 2 \end{pmatrix}^{2}\, "


def test_latex_of_an_ideal_masked_map():
    BB = eb_spectra(W * P)["BB"]
    assert BB.compact().latex() == (
        r"C_{\ell}^{\hat{B}\hat{B}} = \sum_{\ell_1, \ell_2} \frac{(2\ell_1+1)(2\ell_2+1)}{4\pi}\, " + J % r"\ell_2"
        + r"\begin{cases} C_{\ell_1}^{W W}\, C_{\ell_2}^{B B} & \ell_1+\ell_2+\ell\ \text{even} \\ "
        r"C_{\ell_1}^{W W}\, C_{\ell_2}^{E E} & \ell_1+\ell_2+\ell\ \text{odd} \end{cases}")
    d = BB.decouple()
    assert d.latex() == r"\hat{C}_{\ell}^{BB} = C_{\ell}^{B B}" and d.rest == {}
    row = lambda where: (rf"\frac{{2\ell'+1}}{{4\pi}} \sum_{{\ell_1,\ \ell_1+\ell'+\ell\ \text{{{where}}}}} (2\ell_1+1)\, "
                         + J % r"\ell'" + r"C_{\ell_1}^{W W}")
    assert d.definitions() == [
        r"M_{\ell \ell'}^{EE, EE} = M_{\ell \ell'}^{BB, BB} = " + row("even"),
        r"M_{\ell \ell'}^{EE, BB} = M_{\ell \ell'}^{BB, EE} = " + row("odd")]
    assert all(x in d._repr_latex_() for x in (d.latex(), *d.definitions()))


@pytest.mark.parametrize("nonzero", [[], ["TB", "EB"]])
def test_no_minus_sign_after_a_factor(nonzero):
    """Never write something like "3j symbol, - C", which reads as a subtraction. Angle errors give factors like -sin 2Δ."""
    pol = phase(-2, Delta) * P + g1 * h(2) * T
    for s in eb_spectra(W * pol, V * T, SkyStats(nonzero=nonzero)).values():
        assert r"\, -" not in s.compact().latex()


def test_mask_alone_is_kept_apart():
    """Terms with P times only the mask, and those with P times other scan fields, are written separately."""
    U = Scan("U", 0)
    BB = eb_spectra(W * (P + g1 * U * P))["BB"]
    text = BB.compact().latex()
    assert r"C_{\ell_1}^{W W}" in text and r"C_{\ell_1}^{W E}\left[ W\, U \right]" in text
    assert "W W" not in BB.decouple().rest["BB"].compact().latex()
    assert BB.decouple().rest["BB"].latex().startswith("\\begin{aligned}\nD_{\\ell}^{")


def test_gain_mismatch_enters_bb_at_first_order_only_with_a_mask():
    pol, _ = pair()
    first = lambda s: {c for p in s.pieces for c in [p.coef] if {p.a.sky.atom.name, p.b.sky.atom.name} == {"T", "P"}}
    assert not first(eb_spectra(pol)["BB"])
    assert first(eb_spectra(W * pol)["BB"])


def test_errors():
    unmasked = "whole map multiplied by one Mask"
    for pol, temp in [(P, None), (W * P + V * P, None), (W * P + h(4) * conj(P), None), (W * P, T),
                      (Scan("X", 0, real=True) * P, None)]:
        with pytest.raises(ValueError, match=unmasked):
            eb_spectra(pol, temp)["BB"].decouple()
    with pytest.raises(ValueError, match="eb_spectra"):
        power_spectrum(W * P).decouple()
    with pytest.raises(ValueError, match="eb_spectra"):
        eb_spectra(W * (P + h(2) * T))["BB"].decouple().rest["BB"].decouple()
    for x in (P, 1, h(2), W + V, 2 * W, W * h(2)):
        with pytest.raises(ValueError, match="Mask"):
            mixing_matrix(x)
    with pytest.raises(ValueError, match="cannot be called"):
        Mask("E")
    with pytest.raises(ValueError, match="to the sky field"):
        eth(W * P)


def test_products_of_masks():
    text = eb_spectra(V * W * P)["BB"].compact().latex()
    assert r"C_{\ell_1}^{(V\, W) (V\, W)}" in text
    assert r"C_{\ell_1}^{(V\, W) (V\, W)}" in mixing_matrix(V * W).definitions("BB")[0]
    assert Mask("W", latex=r"\mathcal{W}").latex() == r"\mathcal{W}"
