"""LaTeX output. SymPy is only used to simplify and print coefficients."""

from __future__ import annotations

import sympy as sp
from sympy.printing.latex import LatexPrinter

from .algebra import LL, with_merged_phases


# ---------------------------------------------------------------- coefficients


def tidy(c):
    """Shorten a coefficient. It contains no fields or spectra, so this part is left to SymPy.

    Picks the shortest of several rewritings (factoring, double-angle formulas and so on).
    """
    c = sp.sympify(c)
    merged = with_merged_phases(c)
    return _lead_positive(min(_forms(c) + (_forms(merged) if merged != c else []), key=_length))


def _forms(c):
    forms = [c, sp.factor(c), _pull_number(c)]
    if c.has(sp.exp, sp.cos, sp.sin):
        flat = sp.powsimp(sp.expand(c), combine="exp").replace(
            lambda e: e.func == sp.exp, lambda e: sp.cos(-sp.I * e.args[0]) + sp.I * sp.sin(-sp.I * e.args[0])
        )
        flat = sp.expand(flat)
        if not flat.has(sp.I):
            forms += [flat, sp.factor(flat), _by_angle(flat), *_trig_forms(flat)]
    return forms


def _length(c):
    # prefer products such as 2 cos(2x)^2 over sums such as 1 + cos(4x)
    sums = [a for a in c.atoms(sp.Add) if a.as_coeff_Add()[0] != 0 and a.has(sp.cos, sp.sin)]
    return sp.count_ops(c) + 2 * len(sums), c.is_Add, len(str(c))


def _pull_number(c):
    """Pull out a common number and a common minus sign."""
    number, c = c.as_content_primitive()
    sign, c = c.as_coeff_Mul()
    number *= sign
    terms = [t for a in sp.Add.make_args(c) for t in sp.Add.make_args(a)]
    if len(terms) > 1 and all(t.could_extract_minus_sign() for t in terms):
        number, terms = -number, [-t for t in terms]
    return sp.Mul(number, sp.Add(*terms), evaluate=False)


def _lead_positive(c):
    """Turn -a + b into -(a - b), and (-a + b)^2 into (a - b)^2."""
    negative = lambda x: x.is_Add and x.as_ordered_terms()[0].could_extract_minus_sign()
    number, out = 1, []
    for f in sp.Mul.make_args(c):
        base, n = f.as_base_exp()
        if negative(base) and n.is_Integer:
            number, f = number * (-1) ** (n % 2), sp.Add(*[-t for t in base.args]) ** n
        out.append(f)
    if number == 1:
        return sp.Mul(*out, evaluate=False) if len(out) > 1 else out[0]
    front = [f for f in out if f.is_Number]
    return sp.Mul(-sp.Mul(*front), *[f for f in out if not f.is_Number], evaluate=False)


def _by_angle(c):
    """Collect the coefficient of each cos and sin, and factor it."""
    groups = {}
    for t in sp.Add.make_args(sp.expand(c)):
        rest, trig = t.as_independent(sp.cos, sp.sin, as_Add=False)
        groups[trig] = groups.get(trig, 0) + rest
    return _pull_number(sp.Add(*[sp.factor(rest) * trig for trig, rest in groups.items()]))


def _trig_forms(c):
    """Write cos(a x + b y) as a polynomial in cos x, sin x, cos y and sin y, and factor it."""
    smallest = {}
    for f in c.atoms(sp.cos, sp.sin):
        for x, k in sp.expand(f.args[0]).as_coefficients_dict().items():
            if not (x.is_Symbol and k.is_Rational):
                return []
            smallest[x] = min(smallest.get(x, abs(k)), abs(k))
    forms = []
    for div in (1, 2):
        there = {x: x * div / k for x, k in smallest.items()}
        back = {x: x * k / div for x, k in smallest.items()}
        e = sp.expand(sp.expand_trig(sp.expand(c.subs(there, simultaneous=True))))
        for old, new in ((None, None), (sp.cos, sp.sin), (sp.sin, sp.cos)):
            f = e if old is None else e.replace(
                lambda t: t.is_Pow and t.base.func == old and t.exp.is_Integer and t.exp % 2 == 0,
                lambda t: (1 - new(t.base.args[0]) ** 2) ** (t.exp // 2),
            )
            forms.append(sp.factor(sp.expand(f)).subs(back, simultaneous=True))
    return forms


# ---- formulas in ℓ(ℓ+1)


def _shifted(n, ell):
    return ell if n == 0 else rf"({ell}{n:+d})"


def _ladder_latex(powers, ell):
    """Turn {j: power} into Π [(ℓ-j)(ℓ+j+1)]^power. Left-over powers of 1/2 share one root."""
    whole = {j: n // 1 for j, n in powers.items() if n >= 1}
    root = sorted(x for j, n in powers.items() if n % 1 for x in (-j, j + 1))
    text = "".join(
        _shifted(x, ell) + (f"^{{{n}}}" if n > 1 else "")
        for x, n in sorted((x, n) for j, n in whole.items() for x in (-j, j + 1))
    )
    return text + (rf"\sqrt{{{''.join(_shifted(x, ell) for x in root)}}}" if root else "")


def _root_of(p):
    """j if p is (ℓ-j)(ℓ+j+1) = ℓ(ℓ+1) - j(j+1), otherwise None."""
    c = sp.expand(LL - p)
    j = (sp.sqrt(1 + 4 * c) - 1) / 2 if c.is_Integer and c >= 0 else None
    return int(j) if j is not None and j.is_Integer else None


def _split_ell(c, symbols, ell):
    """c = (a coefficient without ℓ(ℓ+1)) × (the factors with it). The latter is returned as LaTeX."""
    front, powers, others = sp.Integer(1), {}, []
    for f in sp.Mul.make_args(sp.factor(c)):
        base, n = f.as_base_exp()
        if not f.has(LL):
            front *= f
            continue
        if base.func == sp.Abs:
            others.append(rf"\left| {_poly_latex(base.args[0], symbols, ell)} \right|" + (f"^{{{n}}}" if n != 1 else ""))
            continue
        k = _leading_number(base)
        base, front = sp.expand(base / k), front * k**n
        j = _root_of(base)
        if j is None:
            text = _poly_latex(base, symbols, ell)
            text = rf"\left({text}\right)" if base.free_symbols == {LL} else rf"\left[ {text} \right]"
            others.append(text + (f"^{{{n}}}" if n != 1 else ""))
        else:
            powers[j] = powers.get(j, 0) + n
    return tidy(front), r"\, ".join(([_ladder_latex(powers, ell)] if powers else []) + others)


def _by_coefficient(p):
    """Turn p = Σ (monomial in coefficients) × (polynomial in ℓ(ℓ+1)) into {monomial: polynomial}, lowest degree first."""
    out = {}
    for t in sp.Add.make_args(sp.expand(p)):
        number, rest = t.as_coeff_Mul()
        rest, power = rest.as_independent(LL, as_Add=False)
        out[rest] = out.get(rest, 0) + number * power
    degree = lambda m: sum(n for _, n in (f.as_base_exp() for f in sp.Mul.make_args(m)) if n.is_number)
    return dict(sorted(out.items(), key=lambda kv: (kv[0] != 1, degree(kv[0]), str(kv[0]))))


def _filter_latex(filt, symbols, ell):
    """Turn ℓ-dependent factors into (number to put in front, [LaTeX, …])."""
    front, text = _split_ell(filt, symbols, ell) if filt.has(LL) else (filt, "")
    number, rest = front.as_coeff_Mul()
    latex = coef_latex(rest, symbols, ell)
    latex = rf"\left({latex}\right)" if rest.is_Add else latex
    return number, [x for x in (latex if rest != 1 else "", text) if x]


def _leading_number(p):
    q = next(iter(_by_coefficient(p).values()))
    return sp.Poly(q, LL).LC() if q.is_polynomial(LL) else sp.Integer(1)


def _poly_latex(p, symbols, ell):
    groups = _by_coefficient(p)
    if len(groups) > 1:
        return _join([_signed(q * m, "", symbols, ell) for m, q in groups.items()])
    (m, q), = groups.items()
    terms = sorted(sp.Add.make_args(q), key=lambda t: -sp.degree(t, LL) if t.has(LL) else 0)
    if len(terms) == 1 or m != 1:
        return _join([_signed(p, "", symbols, ell)])
    return _join([_signed(t, "", symbols, ell) for t in terms])


# ---- LaTeX of coefficients


class _Printer(LatexPrinter):
    """Write e^{iπ/3}, which SymPy turns into (-1)^{1/3}, in its original form (as a cube root it reads as -1)."""

    def _print_Pow(self, expr):
        return self._print(sp.exp(sp.I * sp.pi * expr.exp)) if expr.base == -1 else super()._print_Pow(expr)


def coef_latex(c, symbols, ell=r"\ell"):
    names = {s: latex.replace(r"\ell", ell) if dep else latex for s, (_, latex, dep) in symbols.items()}
    return _Printer({"symbol_names": names}).doprint(c)


def _signed(c, body, symbols, ell=r"\ell"):
    """(sign, coefficient and body). Only the coefficient if body is empty."""
    if c.has(LL):
        c, text = _split_ell(c, symbols, ell)
        body = rf"{text}\, {body}" if body else text
    number, rest = c.as_coeff_Mul()
    negative = bool(number < 0)
    c = rest if abs(number) == 1 else sp.Mul(abs(number), rest, evaluate=False) if rest != 1 else abs(number)
    if c == 1 and body:
        return negative, body
    text = coef_latex(c, symbols, ell)
    if body and c.is_Add:
        text = rf"\left({text}\right)"
    return negative, rf"{text}\, {body}" if body else text


def _join(items, multiline=False, head=""):
    """Join [(is it negative, body)] with + and -."""
    if not items:
        return f"{head} = 0" if head else "0"
    texts = [("-" if neg else "") + t if i == 0 else ("- " if neg else "+ ") + t
             for i, (neg, t) in enumerate(items)]
    if multiline and len(texts) > 1:
        body = " \\\\\n&\\quad ".join(texts)
        return f"\\begin{{aligned}}\n{head} &= {body}\n\\end{{aligned}}"
    return (f"{head} = " if head else "") + " ".join(texts)


# ---------------------------------------------------------------- expressions


def expr_latex(x):
    groups = {}
    for (scan, sky, filt), c in x.terms.items():
        groups.setdefault((scan, sky), []).append((filt, c))
    items = []
    for (scan, sky), terms in groups.items():
        fields = [*_powers(scan), *((sky.latex,) if sky else ())]
        if any(filt.has(LL) for filt, _ in terms):  # collect polynomials in ℓ(ℓ+1) into one coefficient
            terms = [(sp.Integer(1), sum(filt * c for filt, c in terms))]
        for filt, c in terms:
            body = r"\, ".join(([coef_latex(filt, x.symbols)] if filt != 1 else []) + fields)
            items.append(_signed(c if c.has(LL) else tidy(c), body, x.symbols))
    return _join(items)


def _powers(scan):
    """Turn a product of scan fields into [LaTeX, …]: h h* is |h|^2, and h h is (h)^2."""
    left, out = {}, []
    for f in scan:
        left[f] = left.get(f, 0) + 1
    for f in list(left):
        n = min(left[f], left.get(f.conjugate(), 0)) if f.conjugate() != f and not f.conj else 0
        if n:
            out.append(rf"\left| {f.latex} \right|^{{{2 * n}}}")
            left[f] -= n
            left[f.conjugate()] -= n
    return out + [f.latex if n == 1 else rf"\left({f.latex}\right)^{{{n}}}" for f, n in left.items() if n]


def signal_latex(d):
    """Σ S̃_nm e^{-i(nψ+mφ)}, with conjugates side by side: P/2 e^{-2iψ} + P*/2 e^{2iψ}"""
    keys = sorted(d._s, key=lambda k: (max(k, (-k[0], -k[1])), k < (0, 0)))
    items = []
    for n, m in keys:
        s = d.component(n, m)
        if (n, m) == (0, 0):
            items.append((False, s.latex()))
            continue
        body = s.latex() if len(s.terms) == 1 else rf"\left( {s.latex()} \right)"
        wave = _exponential(n, m)
        body = {"1": wave, "-1": "-" + wave}.get(body, rf"{body}\, {wave}")
        items.append((body.startswith("-"), body.removeprefix("-")))
    return _join(items)


def _exponential(n, m):
    """e^{-i(nψ + mφ)}, with the sign of the first angle in front of the exponent: e^{-i(2ψ+4φ)}, e^{i(2ψ+4φ)}"""
    sign = "-" if (n or m) > 0 else ""
    parts = [(k if sign else -k, x) for k, x in ((n, r"\psi"), (m, r"\phi")) if k]
    number = lambda k: "" if abs(k) == 1 else f"{abs(k)} "
    if len(parts) == 1:
        (k, x), = parts
        return rf"e^{{{sign}{number(k)}i {x}}}"
    (a, x), (b, y) = parts
    return rf"e^{{{sign}i ({number(a)}{x} {'+' if b > 0 else '-'} {number(b)}{y})}}"


# ---------------------------------------------------------------- spectra


def _three_j(s1, s2, s):
    return rf"\begin{{pmatrix}} \ell_1 & \ell_2 & \ell \\ {-s1} & {-s2} & {s} \end{{pmatrix}}"


def _product(factors):
    return r"\, ".join(f.latex for f in factors)


def sky_cl(pair, components, ell=r"\ell"):
    """The spectrum C_ℓ^{XY} of two sky components. components is {name: Component}."""
    return rf"C_{{{ell}}}^{{{' '.join(components[x].latex for x in pair)}}}"


def _sky_latex(p, spectrum, expand, ell):
    """The spectrum of the sky fields: (coefficient in front, body)"""
    stats = spectrum.stats
    content = stats.spectrum(p.a.sky, p.b.sky)
    if expand:
        if len(content) == 1:
            (pair, c), = content.items()
            return c, sky_cl(pair, spectrum.components, ell)
        lead = sp.Integer(-1 if next(iter(content.values())).is_negative else 1)
        items = [_signed(lead * c, sky_cl(pair, spectrum.components, ell), {}) for pair, c in content.items()]
        return lead, rf"\left( {_join(items)} \right)"
    a, b = p.a.sky, p.b.sky
    flipped = all(f.conj or (f.atom.real and f.eth < 0) for f in (a, b))
    if flipped and stats.spectrum(a.conjugate(), b.conjugate()) == content:
        a, b = a.conjugate(), b.conjugate()  # C^{P*P*} = C^{PP}, C^{ð̄T ð̄T} = C^{ðT ðT}
    gap = r"\, " if a.eth or b.eth else " "
    return sp.Integer(1), rf"C_{{{ell}}}^{{{a.latex}{gap}{b.latex}}}"


def _fixed_latex(p):
    """A term without a sky field. Only ℓ = 0 if either or both are uniform."""
    if p.a.scan and p.b.scan:
        return rf"C_{{\ell}}^{{{_product(p.a.scan)},\, {_product(p.b.scan)}}}"
    side = p.a.scan or p.b.conjugate().scan
    mean = rf"\left\langle {_product(side)} \right\rangle_{{\Omega}}\, " if side else ""
    return rf"4\pi\, {mean}\delta_{{\ell 0}}"


def _piece_latex(p, spectrum, expand):
    if p.kind == "fixed":
        return _wrap(p, tidy(p.coef), _fixed_latex(p), spectrum)
    ell = r"\ell_2" if p.kind == "coupled" else r"\ell"
    c_sky, sky = _sky_latex(p, spectrum, expand, ell)
    filt = p.a.filt * sp.conjugate(p.b.filt)
    if p.a.filt == p.b.filt:
        filt = sp.Abs(p.a.filt) ** 2
    if expand:
        filt *= p.weight
    number, body = _filter_latex(filt, spectrum.symbols, ell)
    c_sky *= number
    if p.kind == "coupled":
        ja = _three_j(p.a.scan_spin, p.a.sky.spin, p.a.spin)
        jb = _three_j(p.b.scan_spin, p.b.sky.spin, p.b.spin)
        scans = [_product(p.a.scan), _product(p.b.scan)]
        body = [
            r"\sum_{\ell_1, \ell_2} \frac{(2\ell_1+1)(2\ell_2+1)}{4\pi}",
            ja + "^{2}" if ja == jb else ja + r"\, " + jb,
            rf"C_{{\ell_1}}^{{{scans[0]},\, {scans[1]}}}",
            *body,
        ]
    elif p.kind == "mean":
        side = p.a if p.a.scan else p.b
        factors = side.scan if side is p.a else side.conjugate().scan
        body = [rf"\left\langle {_product(factors)} \right\rangle_{{\Omega}}", *body]
    body = r"\, ".join([*body, sky])

    return _wrap(p, tidy(p.sign * p.coef * c_sky), body, spectrum)


def _wrap(p, c, body, spectrum):
    """Put the coefficient in front, and wrap in Re[ ] or Im[ ]."""
    if not p.part:
        return _signed(c, body, spectrum.symbols)
    number, rest = c.as_coeff_Mul()
    factors = sp.Mul.make_args(rest)
    outer = sp.Mul(*[f for f in factors if f.is_real])
    inner = sp.Mul(*[f for f in factors if not f.is_real])
    outer = sp.Mul(number, outer, evaluate=False) if outer != 1 else number
    neg, inner = _signed(inner, body, spectrum.symbols)
    op = r"\mathrm{Re}" if p.part == "re" else r"\mathrm{Im}"
    return _signed(outer, rf"{op}\left[ {'-' if neg else ''}{inner} \right]", spectrum.symbols)


def spectrum_latex(spectrum, expand, multiline):
    items = [_signed(tidy(c), sky_cl(pair, spectrum.components), spectrum.symbols) for pair, c in spectrum.direct.items()]
    items += [_piece_latex(p, spectrum, expand) for p in spectrum.pieces]
    return _join(items, multiline, spectrum.head)
