"""Write the results of `eb_spectra` in a short form, with E and B of the scan fields and the parity of ℓ1+ℓ2+ℓ.

Collect the estimator by sky field S:  P̂ = Σ_S F_S S. F_S depends only on the scan and has spin (spin of P̂) - (spin of S).
Split F_S into E and B like the sky, so that all coefficients obey the conjugation rule of a real field:

    spin s > 0    F_ℓm = -(E + iB)_ℓm        (as in healpy)
    spin 0        F = E + iB, with E the real part and B the imaginary part
    spin s < 0    use E and B of the complex conjugate field (spin |s|)

The 3j symbols of P̂ and P̂* are related by (ℓ1 ℓ2 ℓ; s1 s2 -s) = (-1)^{ℓ1+ℓ2+ℓ} (ℓ1 ℓ2 ℓ; -s1 -s2 s). So if the
coefficient of F_S S is split into real and imaginary parts, treating E, B etc. as real, only these parts remain (leaving
out the common 3j symbols and geometric factors):

    ℓ1+ℓ2+ℓ    T̂          Ê           B̂
    even        Re Z       -Re Z      -Im Z          Z = Σ_S F_S S
    odd         i Im Z     -i Im Z     i Re Z

The table does not depend on the spin of P̂. If the spins of the two estimators add up to an odd number, the whole gets -1.
T̂ is real, so its terms in S and S* are conjugates; only one of them is taken, times 2.
In the cross-spectrum of two maps, F and G of the second map are written F' and G'.

Terms with only a mask W are kept as W, not merged with other scan fields. W is real, so its only component is W itself,
and C^{WW} is written instead of C^{EE}[W].
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import sympy as sp

from .algebra import Expr, Factor, parity
from .orders import kept, split
from .render import _filter_latex, _join, _powers, _product, _signed, _three_j, sky_cl, tidy
from .spectrum import _order, _part, _sides

I, ONE = sp.I, sp.Integer(1)

#: component → (coefficient, which part of Z) for ℓ1+ℓ2+ℓ (even, odd)
PARTS = {"T": ((ONE, "re"), (I, "im")), "E": ((-ONE, "re"), (-I, "im")), "B": ((-ONE, "im"), (I, "re"))}


@dataclass(frozen=True)
class Term:
    """The term of an estimator with the sky field `sky` (or None): coef × (scan field) × filt × sky.

    label is the LaTeX of the scan field or its complex conjugate, chosen so that the spin is not negative. Empty if uniform.
    For a term with only a mask, mask holds its LaTeX, and the coefficient is split into coef (real) × phase.
    """

    sky: Factor | None
    filt: sp.Expr
    coef: sp.Expr
    label: str = ""
    scan_spin: int = 0
    real: bool = False
    mask: str = ""
    phase: sp.Expr = ONE
    field_name: str = ""  # name of the newly defined scan field, without the * of a conjugate
    order: tuple[int, ...] = ()  # orders in the small quantities (`spinspec.orders`)

    @property
    def spin(self):
        return self.scan_spin + (self.sky.spin if self.sky else 0)

    @property
    def three_j(self):
        return _three_j(self.scan_spin, self.sky.spin, self.spin)

    @property
    def weight(self):
        """The ℓ2-dependent factor (real)."""
        return self.filt * self.sky.weight

    def amplitudes(self):
        """Contributions to Z, {(component of the scan field, component of the sky field): coefficient}, without coef."""
        s = self.scan_spin
        if not self.label:
            scan = {"": self.coef}
        elif self.mask:
            scan = {self.mask: self.phase}
        elif s == 0:
            scan = {"E": ONE} if self.real else {"E": ONE, "B": I}
        else:
            scan = {"E": -ONE, "B": -I} if s > 0 else {"E": -parity(s), "B": parity(s) * I}
        sky = self.sky.response if self.sky else {"": ONE}
        return {(u, x): sp.sympify(c * r) for u, c in scan.items() for x, r in sky.items()}


def _terms(x: Expr, letter: str, names: dict, real=False, cuts=()) -> list[Term]:
    """The terms of the estimator x. Newly named scan fields are added to names as {LaTeX: expression}.

    With cuts (the orders kept by `truncate`), terms are split into parts of definite order.
    """
    used = {}
    return [replace(t, order=k) for k, part in split(x, cuts) for t in _terms_of(part, letter, names, real, used)]


def _terms_of(x, letter, names, real, used):
    groups = {}
    for side, c in _sides(x):
        if not side.filt.is_real:
            raise ValueError("compact() needs ell-dependent coefficients to be real (add real=True to the Coeff)")
        sky = side.sky
        if real and sky and sky.conjugate() != sky:
            other = sky.conjugate()
            if (other.conj, other.eth < 0) < (sky.conj, sky.eth < 0):
                continue
            c = 2 * c
        # Terms with only a mask are not merged with other scan fields, so that `decouple` can separate the effect of the mask
        alone = side.scan if all(f.is_mask for f in side.scan) else "scanned"
        groups.setdefault((sky, side.filt, alone), []).append((side.scan, c))
    out = []
    for (sky, filt, alone), items in groups.items():
        if not alone:
            (_, c), = items
            out.append(Term(sky, filt, c))
            continue
        front, rest = _pull([c for _, c in items])
        if alone != "scanned":
            name = r"\, ".join(_powers(alone))
            name = name if len(alone) == 1 else f"({name})"
            out.append(Term(sky, filt, front, name, 0, True, name, rest[0]))
            continue
        field = Expr({(scan, None, ONE): c for (scan, _), c in zip(items, rest)}, x.symbols)
        field_name = ""
        if len(items) == 1 and rest[0] == 1:
            (scan, *_), = (field if field.spin >= 0 else field.conj()).terms
            label = _product(scan)
        else:
            base = sky.latex if sky else "0"
            used[base] = n = used.get(base, 0) + 1
            label = f"{letter}_{{{base}{f',{n}' if n > 1 else ''}}}"
            field_name = label
            names[field_name] = field
            label += "" if field.spin >= 0 else "^{*}"
        out.append(Term(sky, filt, front, label, field.spin, field == field.conj(), field_name=field_name))
    return out


def _pull(coefs):
    """Pull the common real factor out of a list of coefficients: (factor, remaining list)."""
    split = []
    for c in coefs:
        number, rest = sp.factor(c).as_coeff_Mul()
        powers = {}
        for f in sp.Mul.make_args(rest):
            base, n = f.as_base_exp()
            if f.is_real and n.is_Integer and n > 0:
                powers[base] = n
        split.append((number, powers))
    number = sp.gcd_list([abs(n) for n, _ in split]) if all(n.is_Rational for n, _ in split) else ONE
    if all(n.is_negative for n, _ in split):
        number = -number
    common = {b: min(p[b] for _, p in split) for b in split[0][1] if all(b in p for _, p in split)}
    front = number * sp.Mul(*[b**n for b, n in common.items()])
    rest = [sp.expand(sp.cancel(sp.factor(c) / front)) for c in coefs]
    return front, [tidy(sp.powsimp(c, combine="exp")) for c in rest]


class CompactSpectrum:
    """The result of `PowerSpectrum.compact()`.

    fields  the newly named scan fields in the formula, {LaTeX: expression}. `Expr.evaluate_pixel` gives their values
    """

    def __init__(self, spectrum):
        source, cuts = spectrum.source, spectrum.cuts
        name = source.name
        self.spectrum, self.name, names = spectrum, name, {}
        cross = source.second is not None

        def terms(letter, second):
            pol, temp = source.second if second else source.first
            mark = lambda x: f"{{{x}'}}" if second else x
            return _terms(temp, mark("G"), names, True, cuts) if letter == "T" else _terms(pol, mark("F"), names, cuts=cuts)

        a = terms(name[0], False)
        same = not cross and (name[0] == "T") == (name[1] == "T")  # are both the same estimator?
        b = a if same else terms(name[1], cross)
        self._items = [_signed(tidy(c), sky_cl(xy, spectrum.components), spectrum.symbols) for xy, c in spectrum.direct.items()]
        pairs = {}
        for i, p in enumerate(a):
            for j, q in enumerate(b):
                if not kept(cuts, p.order, q.order):
                    continue
                content = self._content(p, q)
                if same and j < i:  # (i, j) and (j, i) have the same form
                    p_, q_, i_, j_ = q, p, j, i
                    content = [{((v, u), xy): c for ((u, v), xy), c in part.items()} for part in content]
                else:
                    p_, q_, i_, j_ = p, q, i, j
                old = pairs.setdefault((i_, j_), (p_, q_, [{}, {}]))[2]
                for total, part in zip(old, content):
                    for (uv, xy), c in part.items():
                        uv = tuple(sorted(uv, reverse=True)) if p_.label == q_.label else uv
                        total[uv, xy] = total.get((uv, xy), 0) + c
        order = {"mean": 0, "coupled": 1, "fixed": 2}
        found = [(self._kind(p, q), p, q, parts) for p, q, parts in pairs.values()]
        #: pairs of terms, [(kind, p, q, [even, odd])]. See `_content` for the last item
        self.parts = []
        for kind, p, q, parts in sorted((x for x in found if x[0]), key=lambda x: (order[x[0]], not x[1].mask, not x[2].mask)):
            if spectrum.rest and p.mask and q.mask and p.sky:
                continue
            parts = [{k: c for k, c in ((k, sp.expand(c)) for k, c in part.items()) if c != 0} for part in parts]
            if any(parts[: 2 if kind == "coupled" else 1]):
                self.parts.append((kind, p, q, parts))
                self._items += getattr(self, f"_{kind}")(p, q, *parts)
        used = {t.field_name for _, p, q, _ in self.parts for t in (p, q) if t.field_name}
        self.fields = {k: x for k, x in names.items() if k in used}

    def _kind(self, p, q):
        """The kind of a pair. None for pairs that vanish and those already in `spectrum.direct`."""
        if (p.sky is None) != (q.sky is None):
            return None
        if p.sky is None:
            return "fixed" if (p.label and q.label) or self.name == "TT" else None
        if p.label and q.label:
            return "coupled"
        return "mean" if (p.label or q.label) and p.scan_spin == q.scan_spin == 0 else None

    def _content(self, p, q):
        """[even, odd], each {((u, v), (X, Y)): coefficient} of C^{uv}[pair of scan fields] C^{XY}."""
        out = []
        stats, components = self.spectrum.stats, self.spectrum.components
        overall = parity(p.spin + q.spin) if p.sky and p.label and q.label else 1  # the (-1)^{s+t} of the formula (`Piece.sign`)
        for (ca, pa), (cb, pb) in zip(PARTS[self.name[0]], PARTS[self.name[1]]):
            part, sign = {}, overall * ca * sp.conjugate(cb)
            left = {k: _part(z, pa) for k, z in p.amplitudes().items()}
            right = {k: _part(z, pb) for k, z in q.amplitudes().items()}
            for (u, x), za in left.items():
                for (v, y), zb in right.items():
                    if x and y and not stats.correlated(components[x], components[y]):
                        continue
                    key = (u, v), tuple(sorted((x, y), key=_order))
                    part[key] = part.get(key, 0) + sign * za * zb
            out.append(part)
        return out

    # ---- LaTeX of the terms. Each returns [(is it negative, body), …]

    def _mean(self, p, q, even, _):
        """A uniform term with the full-sky mean of a scan field. ℓ1 = 0, so only the even part."""
        field = p if p.label else q
        items = []
        for (uv, xy), c in even.items():
            u = "".join(uv)
            number, body = _filter_latex(p.weight * q.weight, self.spectrum.symbols, r"\ell")
            mean = rf"\left\langle {field.label} \right\rangle_{{\Omega}}"
            if not field.real:
                mean = rf"\mathrm{{{'Re' if u == 'E' else 'Im'}}}\left[ {mean} \right]"
            body = r"\, ".join([mean, *body, sky_cl(xy, self.spectrum.components)])
            items.append(_signed(tidy(c * field.coef * number), body, self.spectrum.symbols))
        return items

    def _fixed(self, p, q, even, _):
        """Terms that do not depend on the sky."""
        items = []
        for ((u, v), _), c in even.items():
            if u and v:
                body = _scan_cl(p, q, u, v, r"\ell")
            else:
                field = p if u else q
                mean = rf"\left\langle {field.label} \right\rangle_{{\Omega}}\, " if u or v else ""
                body = rf"4\pi\, {mean}\delta_{{\ell 0}}"
            coef = sp.Mul(*[t.coef for t in (p, q) if t.label])
            items.append(_signed(tidy(c * coef), body, self.spectrum.symbols))
        return items

    def _coupled(self, p, q, even, odd):
        symbols, components = self.spectrum.symbols, self.spectrum.components
        # Put the common coefficient in front of Σ; if there is none, at least its sign (to avoid a - after the 3j symbols)
        first = next(iter((even or odd).values()))
        same = all((c / first).is_number for part in (even, odd) for c in part.values())
        lead = first if same else first.as_coeff_Mul()[0]
        even, odd = ({k: c / lead for k, c in part.items()} for part in (even, odd))
        skies = {xy for part in (even, odd) for _, xy in part}
        one_sky = len(skies) == 1

        def entry(part):
            items = []
            for ((u, v), xy), c in part.items():
                body = _scan_cl(p, q, u, v, r"\ell_1") + ("" if one_sky else r"\, " + sky_cl(xy, components, r"\ell_2"))
                items.append(_signed(tidy(c), body, symbols))
            return _join(items), len(items)

        number, factors = _filter_latex(p.weight * q.weight, symbols, r"\ell_2")
        ja, jb = p.three_j, q.three_j
        only_even = not odd and any(t.scan_spin == t.sky.spin == 0 for t in (p, q))  # the 3j symbol vanishes for an odd sum
        (text, n), (other, _) = entry(even), entry(odd)
        total = r"\ell_1+\ell_2+\ell"
        if odd and odd == {k: -c for k, c in even.items()}:
            text = rf"(-1)^{{{total}}}\, " + (rf"\left( {text} \right)" if n > 1 else text)
        elif not only_even and even != odd:
            text = rf"\begin{{cases}} {text} & {total}\ \text{{even}} \\ {other} & {total}\ \text{{odd}} \end{{cases}}"
        elif n > 1:
            text = rf"\left( {text} \right)"
        body = [
            r"\sum_{\ell_1, \ell_2} \frac{(2\ell_1+1)(2\ell_2+1)}{4\pi}",
            ja + "^{2}" if ja == jb else ja + r"\, " + jb,
            *factors,
            text,
        ]
        if one_sky:
            xy, = skies
            body.append(sky_cl(xy, components, r"\ell_2"))
        return [_signed(tidy(sp.factor(lead * p.coef * q.coef * number)), r"\, ".join(body), symbols)]

    # ---- output

    def latex(self, multiline=True) -> str:
        """LaTeX of the formula. For F_{…} and G_{…}, see `definitions()`."""
        return _join(self._items, multiline, self.spectrum.head)

    def definitions(self) -> list[str]:
        """LaTeX of the definitions of F_{…} and G_{…} in the formula."""
        return [f"{name} = {x.latex()}" for name, x in self.fields.items()]

    def _repr_latex_(self):
        lines = r" \\[1ex] ".join([self.latex(), *self.definitions()])
        return rf"$\displaystyle \begin{{gathered}} {lines} \end{{gathered}}$"


def _scan_cl(p, q, u, v, ell):
    """C^{uv}[A, B] = 1/(2ℓ+1) Σ_m u^A_ℓm (v^B_ℓm)*. Written once if A = B. Masks are not put in [ ]: C^{WW}, C^{WE}[B]"""
    fields = r",\, ".join(dict.fromkeys(t.label for t in (p, q) if not t.mask))
    return rf"C_{{{ell}}}^{{{u} {v}}}" + (rf"\left[ {fields} \right]" if fields else "")
