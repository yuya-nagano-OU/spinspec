"""The derived formula for C_ℓ as data, one item per term.

For using the formula in other forms than LaTeX (code in another language, JSON, a table) or evaluating it your own way:

    for t in eb_spectra(m.P)["BB"].terms:
        print(t.kind, t.coef, t.scan, t.three_j, t.sky)

Coefficients and weights are ordinary SymPy expressions. Symbols have the names of the `Coeff`s ("g[1]" with a detector
number), and ℓ is the symbol `ell`. An ℓ-dependent coefficient b becomes the function b(ell).
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from .algebra import LL, Factor

#: the SymPy symbol for ℓ
ell = sp.Symbol("ell", integer=True, nonnegative=True)


@dataclass(frozen=True)
class SpectrumTerm:
    """One term of C_ℓ. C_ℓ is the sum of the values of all terms (0 for ℓ < `PowerSpectrum.lmin`).

    Take the real part of the value below if `part` is "re", the imaginary part if "im", and the value itself if "". Σ_XY
    runs over the pairs in `sky`, and w are their weights.

        kind         value
        "direct"     coef Σ_XY w_XY(ℓ) C_ℓ^{XY}
        "mean"       coef ⟨A⟩ Σ_XY w_XY(ℓ) C_ℓ^{XY}                    scan = (A,)
        "coupled"    coef Σ_{ℓ1 ℓ2} (2ℓ1+1)(2ℓ2+1)/4π (3j)(3j) C_ℓ1^{AB} Σ_XY w_XY(ℓ2) C_ℓ2^{XY}      scan = (A, B)
        "fixed"      coef C_ℓ^{AB}                                       scan = (A, B). Does not depend on the sky
        "monopole"   coef 4π ⟨A⟩ δ_{ℓ0}                                  scan = (A,). ⟨A⟩ = 1 if ()

    scan      The scan fields. A and B are products of fields, as tuples of factors. A factor f has a name f.name, a flag
              f.conj for the conjugate, and a spin f.spin.
              ⟨A⟩ is the full-sky mean, and C_ℓ^{AB} = 1/(2ℓ+1) Σ_m A_ℓm B*_ℓm
    three_j   The lower rows of the two 3j symbols. Both upper rows are (ℓ1, ℓ2, ℓ)
    sky       {(X, Y): w_XY(ell)}. A √ has a negative argument only at small ℓ2 where the 3j symbol vanishes
    """

    kind: str
    coef: sp.Expr
    part: str = ""
    scan: tuple[tuple[Factor, ...], ...] = ()
    three_j: tuple[tuple[int, int, int], ...] = ()
    sky: dict[tuple[str, str], sp.Expr] | None = None


def spectrum_terms(spectrum) -> list[SpectrumTerm]:
    out = []
    if spectrum.direct:
        out.append(SpectrumTerm("direct", sp.Integer(1), sky={k: _weight(c, spectrum) for k, c in spectrum.direct.items()}))
    return out + [_term(p, spectrum) for p in spectrum.pieces]


def _term(p, spectrum) -> SpectrumTerm:
    a, b = p.a.scan, p.b.scan
    single = tuple(x for x in (a, p.b.conjugate().scan) if x)  # only one of them: ⟨A⟩⟨1⟩*, or ⟨1⟩⟨B⟩* = ⟨B*⟩
    if p.kind == "fixed":
        return SpectrumTerm("fixed", p.coef, p.part, (a, b)) if a and b else SpectrumTerm("monopole", p.coef, p.part, single)
    weight = p.a.filt * sp.conjugate(p.b.filt) * p.weight
    sky = {k: _weight(c * weight, spectrum) for k, c in spectrum.content(p).items()}
    if p.kind != "coupled":
        return SpectrumTerm(p.kind, p.coef, p.part, single, sky=sky)
    rows = tuple((-x.scan_spin, -x.sky.spin, x.spin) for x in (p.a, p.b))
    return SpectrumTerm("coupled", p.sign * p.coef, p.part, (a, b), rows, sky)


def _weight(c, spectrum) -> sp.Expr:
    """Make it a function of ℓ by replacing the symbols for ℓ(ℓ+1) and for ℓ-dependent coefficients."""
    c = c.subs({s: sp.Function(name)(ell) for s, (name, _, dep) in spectrum.symbols.items() if dep})
    c = c.replace(lambda e: e.is_Pow and e.exp.is_Rational and e.exp.q == 2 and e.has(LL),
                  lambda e: sp.factor(e.base.subs(LL, ell * (ell + 1))) ** e.exp)
    return c.subs(LL, ell * (ell + 1))
