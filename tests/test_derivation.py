"""Check the derived formulas themselves (tests A and B)."""

import sympy as sp

from spinspec import Coeff, Orientation, Sky, SkyStats, conj, eb_spectra, phase, power_spectrum

T, P = Sky("T", 0, real=True), Sky("P", 2)
g, h = Coeff("g"), Orientation("h")
G = sp.Symbol("g")
SUM = r"\sum_{\ell_1, \ell_2} \frac{(2\ell_1+1)(2\ell_2+1)}{4\pi}\, "


def J(*spins):
    return r"\begin{pmatrix} \ell_1 & \ell_2 & \ell \\ %d & %d & %d \end{pmatrix}" % spins


def shape(cl):
    """Each term as (kind, pair of scan fields, pair of sky fields, coefficient, part)."""
    text = lambda fs: "·".join(f.atom.name + "*" * f.conj for f in fs)
    return {
        (p.kind, (text(p.a.scan), text(p.b.scan)), (text([p.a.sky]), text([p.b.sky])), p.sign * p.coef, p.part)
        for p in cl.pieces
    }


def test_A():
    cl = power_spectrum(P + g * h(2) * T)
    assert shape(cl) == {
        ("direct", ("", ""), ("P", "P"), 1, ""),
        ("coupled", ("h(2,0)", "h(2,0)"), ("T", "T"), sp.Abs(G) ** 2, ""),
    }
    assert cl.latex(multiline=False) == (
        r"C_{\ell} = C_{\ell}^{P P} + \left|{g}\right|^{2}\, " + SUM + J(-2, 0, 2)
        + r"^{2}\, C_{\ell_1}^{{}_{2,0}\tilde{h},\, {}_{2,0}\tilde{h}}\, C_{\ell_2}^{T T}"
    )


def test_B_auto():
    cl = power_spectrum(P + 2 * h(2) * T + h(4) * conj(P))
    assert shape(cl) == {
        ("direct", ("", ""), ("P", "P"), 1, ""),
        ("coupled", ("h(2,0)", "h(2,0)"), ("T", "T"), 4, ""),
        ("coupled", ("h(2,0)", "h(4,0)"), ("T", "P*"), 4, "re"),  # 2 × 2 Re
        ("coupled", ("h(4,0)", "h(4,0)"), ("P*", "P*"), 1, ""),
    }
    assert J(-2, 0, 2) + r"\, " + J(-4, 2, 2) in cl.latex()


def test_B_cross_term_needs_TE():
    B = P + 2 * h(2) * T + h(4) * conj(P)
    assert len(power_spectrum(B, stats=SkyStats(zero=["TE"])).pieces) == 3


def test_B_with_conjugate():
    B = P + 2 * h(2) * T + h(4) * conj(P)
    cl = power_spectrum(B, B.conj())
    assert [p for p in shape(cl) if p[0] == "direct"] == [("direct", ("", ""), ("P", "P*"), 1, "")]
    assert len(cl.pieces) == 4 and all(p.part == "" for p in cl.pieces)


def test_B_direct_part_separates():
    out = eb_spectra(P + 2 * h(2) * T + h(4) * conj(P))
    assert out["EE"].direct == {("E", "E"): 1}
    assert out["BB"].direct == {("B", "B"): 1}
    assert out["EB"].direct == {}


def test_section_4_spectra():
    stats = SkyStats(nonzero=["TB", "EB"])
    p, t = [next(iter(x.terms))[1] for x in (P, T)]
    assert stats.spectrum(p, p) == {("E", "E"): 1, ("B", "B"): 1}
    assert stats.spectrum(p, p.conjugate()) == {("E", "E"): 1, ("B", "B"): -1, ("E", "B"): 2 * sp.I}
    assert stats.spectrum(t, p) == {("T", "E"): -1, ("T", "B"): sp.I}
    assert stats.spectrum(t, p.conjugate()) == {("T", "E"): -1, ("T", "B"): -sp.I}


def test_rotation_mixes_E_and_B():
    d = Coeff("Delta", real=True)
    out = eb_spectra(phase(-2, d) * P)
    D = sp.Symbol("Delta", real=True)
    expected = {
        "EE": {("E", "E"): sp.cos(2 * D) ** 2, ("B", "B"): sp.sin(2 * D) ** 2},
        "BB": {("E", "E"): sp.sin(2 * D) ** 2, ("B", "B"): sp.cos(2 * D) ** 2},
        # P̂ = e^{-2iΔ}P, so Ê = cE + sB and B̂ = cB - sE
        "EB": {("E", "E"): -sp.sin(4 * D) / 2, ("B", "B"): sp.sin(4 * D) / 2},
    }
    for name, want in expected.items():
        assert out[name].direct.keys() == want.keys()
        for k, c in want.items():
            assert sp.simplify((out[name].direct[k] - c).rewrite(sp.exp)) == 0
