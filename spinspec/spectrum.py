"""Derive the ensemble-averaged power spectrum from expressions in normal form.

For terms a = c_a H_a S_a (spins s1 + s2 = s) and b = c_b H_b S_b (t1 + t2 = t),

    C_ℓ^{ab} = c_a c_b* (-1)^{s+t} Σ_{ℓ1 ℓ2} (2ℓ1+1)(2ℓ2+1)/4π
               (ℓ1 ℓ2 ℓ; -s1 -s2 s) (ℓ1 ℓ2 ℓ; -t1 -t2 t) C_ℓ1^{HaHb} C_ℓ2^{SaSb}

A term without scan fields has H = 1, which leaves only ℓ1 = 0:
    both have H = 1       c_a c_b* C_ℓ^{SaSb}
    only one has H = 1    the same times the full-sky mean ⟨H⟩ of the other, which is 0 unless H has spin 0

A term without a sky field (such as a sky-independent HWP synchronous signal) is a fixed map set by the scan:
    neither has a sky field    c_a c_b* C_ℓ^{HaHb}. If H = 1, only ℓ = 0 remains: 4π⟨Ha⟩⟨Hb⟩*
    only one has a sky field   0, because sky fields have zero mean (in a single observation, it is scatter around 0)

The spectrum of a sky field with ð is that of the original field times the √((ℓ-j)(ℓ+j+1)) (`Piece.weight`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations

import sympy as sp

from . import orders
from .algebra import LL, Component, Expr, Factor, SpinError, _merge, as_expr, parity


# ---------------------------------------------------------------- correlations of sky fields


class SkyStats:
    """Which components of the sky fields (T, E, B, …) are correlated.

    By default, only pairs of different parity (B with T or E) vanish. `odd` of `Sky` sets the parity.
    Change this with `nonzero=["TB", "EB"]` or `zero=[("T", "E_dust")]`. Names not in the expression give a warning.
    """

    def __init__(self, zero=(), nonzero=()):
        self.zero, self.nonzero = _pairs("zero", zero), _pairs("nonzero", nonzero)
        if self.zero & self.nonzero:
            raise ValueError("the same pair is in both zero and nonzero")
        if same := [min(p) for p in self.zero if len(p) == 1]:
            raise ValueError(f"zero cannot contain a component with itself ({same[0]!r}); pass a C_ell of 0 instead")

    def check(self, components):
        """Warn about names in zero and nonzero that the expression does not have. Not an error, since one SkyStats may serve
        many expressions."""
        unknown = {x for p in self.zero | self.nonzero for x in p} - set(components) - {"T", "E", "B"}
        if unknown:
            warnings.warn(f"SkyStats names components that are not in the expression: {', '.join(sorted(unknown))}. This is fine "
                          f"unless it is a typo (components here: {', '.join(sorted(components, key=_order))})", stacklevel=3)

    def correlated(self, x: Component, y: Component) -> bool:
        pair = frozenset((x.name, y.name))
        if x.name == y.name or pair in self.nonzero:
            return True
        return pair not in self.zero and x.odd == y.odd

    def spectrum(self, a: Factor, b: Factor) -> dict[tuple[str, str], sp.Expr]:
        """The coefficients of C^{ab} = Σ r^a_X (r^b_Y)* C^{XY}. C^{XY} is real and symmetric in X and Y.

        The ℓ-dependent factor from ð (`Factor.weight`) is not included.
        """
        out, left, right = {}, a.response, b.response
        for x in a.components:
            for y in b.components:
                if self.correlated(x, y):
                    pair = tuple(sorted((x.name, y.name), key=_order))
                    out[pair] = sp.expand(out.get(pair, 0) + left[x.name] * sp.conjugate(right[y.name]))
        return {k: c for k, c in out.items() if c != 0}


def _pairs(where, given) -> set[frozenset[str]]:
    given = [given] if isinstance(given, str) else list(given)
    for p in given:
        if len(p) != 2 or not all(isinstance(x, str) for x in p):
            raise ValueError(f'{where} must list pairs of components, and {p!r} is not one: {where}=["TE", ("T", "E_dust")]')
    return {frozenset(p) for p in given}


def _order(x):
    return ("TEB".find(x) if x in ("T", "E", "B") else 3, x)


# ---------------------------------------------------------------- pairs of terms


@dataclass(frozen=True)
class Side:
    """A term without its coefficient: a product of scan fields, a sky field (or None), and an ℓ-dependent coefficient."""

    scan: tuple[Factor, ...]
    sky: Factor | None
    filt: sp.Expr

    @property
    def scan_spin(self):
        return sum(f.spin for f in self.scan)

    @property
    def spin(self):
        return self.scan_spin + (self.sky.spin if self.sky else 0)

    def conjugate(self):
        scan = tuple(sorted((f.conjugate() for f in self.scan), key=Factor.sort_key))
        return Side(scan, self.sky.conjugate() if self.sky else None, sp.conjugate(self.filt))


@dataclass(frozen=True)
class Piece:
    """One term of the formula. Its value is part(coef × structure), where part is "", "re" or "im"."""

    a: Side
    b: Side
    coef: sp.Expr
    part: str = ""

    @property
    def kind(self):
        if self.a.sky is None:
            return "fixed"  # b too: pairs where only one side has a sky field are never made
        n = bool(self.a.scan) + bool(self.b.scan)
        return ("direct", "mean", "coupled")[n]

    @property
    def sign(self):
        """The (-1)^{s+t} of the formula. For terms with H = 1 it cancels the sign of the 3j symbols."""
        return parity(self.a.spin + self.b.spin) if self.kind == "coupled" else 1

    @property
    def weight(self):
        """The ℓ-dependent factor from ð."""
        return self.a.sky.weight * self.b.sky.weight if self.a.sky else sp.Integer(1)

    def scan_is_real(self):
        same = self.a.scan == self.b.scan
        own = all(f.atom.real for f in (*self.a.scan, *self.b.scan))
        return same or own


def _cost(a, b):
    """For choosing the displayed form: few conjugates (and ð̄) on the scan fields first, then on the sky fields."""
    return (
        sum(f.conj for f in (*a.scan, *b.scan)),
        sum(x.sky.conj for x in (a, b) if x.sky),
        sum(x.sky.eth < 0 for x in (a, b) if x.sky),
    )


@dataclass(frozen=True)
class SpectrumSource:
    """The estimators (P̂, T̂) before the split into E and B. Only a cross-spectrum has a second map."""

    name: str
    first: tuple[Expr, Expr | None]
    second: tuple[Expr, Expr | None] | None = None

    @property
    def maps(self):
        return (self.first,) if self.second is None else (self.first, self.second)


@dataclass(frozen=True)
class SpectrumInputs:
    """The names needed to evaluate one spectrum. Pass coeffs and ell_coeffs in the same dictionary."""

    coeffs: tuple[str, ...]
    ell_coeffs: tuple[str, ...]
    sky: tuple[tuple[str, str], ...]
    maps: tuple[str, ...]


class PowerSpectrum:
    """The result of `power_spectrum` and `eb_spectra`.

    terms: a list of the terms (`SpectrumTerm`), for working with the formula as data. lmin: the value is 0 below this ℓ.
    The rest is internal and may change.

    pieces: a list of the terms. direct: the uncoupled terms in T, E, B as {(X, Y): coefficient} (eb_spectra only).
    components: the sky components in the formula, {name: Component}.
    rest: is this what remains without the sky spectra seen through the mask alone? (from `decouple`; written D_ℓ)
    cuts: the orders kept by `truncate` and `order` (`spinspec.orders.Cut`).
    """

    def __init__(self, pieces, symbols, stats, components, label="", direct=None, lmin=0, source=None, rest=False, cuts=()):
        self.pieces, self.symbols, self.stats, self.components = list(pieces), symbols, stats, components
        self.label, self.direct, self.lmin, self.rest = label, dict(direct or {}), lmin, rest
        self.source: SpectrumSource | None = source
        self.cuts = tuple(cuts)
        self.pair: tuple[Expr, Expr] | None = None  # (x, y); power_spectrum only
        self.family = {}      # the spectra made together, {"EE": …, "BB": …}; eb_spectra only
        self._cut_families = {}  # the family cut at given orders, {cuts: family}; shared by the spectra made together

    @property
    def terms(self) -> list:
        """The terms as a list of data (`spinspec.terms.SpectrumTerm`), for using the formula without going through LaTeX."""
        from .terms import spectrum_terms

        return spectrum_terms(self)

    def required_inputs(self) -> SpectrumInputs:
        """The constants, ℓ-dependent coefficients, pairs of sky components and scan fields (with masks) left in the formula.

        `maps` are the names to pass as maps to evaluate_maps, or as h_lm to evaluate.
        For the h needed to compute K, see kernel_inputs() of the map_make result.
        """
        pairs, maps = set(self.direct), set()
        weights = list(self.direct.values())
        for p in self.pieces:
            weights.append(p.coef)
            maps.update(f.name for f in (*p.a.scan, *p.b.scan))
            if p.kind != "fixed":
                pairs.update(self.content(p))
                weights.append(p.a.filt * sp.conjugate(p.b.filt))

        used = {s for w in weights for s in w.free_symbols if s != LL}
        constants, filters = [], []
        for symbol in used:
            name, _, dep = self.symbols[symbol]
            (filters if dep else constants).append(name)
        return SpectrumInputs(tuple(sorted(constants)), tuple(sorted(filters)), tuple(sorted(pairs)), tuple(sorted(maps)))

    def content(self, p: Piece) -> dict[tuple[str, str], sp.Expr]:
        """The pairs of sky components that affect the value of p, with their coefficients. Pairs whose real or imaginary
        part always vanishes are left out.

        In B̂B̂ with only a mask, for example, the scan spectrum is real and the coefficient of EB imaginary, so EB has no effect.
        """
        content = self.stats.spectrum(p.a.sky, p.b.sky)
        if not p.part or not p.scan_is_real():
            return content
        weight = p.coef * p.a.filt * sp.conjugate(p.b.filt)
        return {k: c for k, c in content.items() if sp.expand(_part(weight * c, p.part)) != 0}

    @cached_property
    def neglected(self) -> frozenset[frozenset[str]]:
        """The correlations taken as 0 that would affect this formula if it were derived again with them."""
        assumed = {frozenset((a.name, b.name)) for a, b in combinations(self.components.values(), 2)
                   if not self.stats.correlated(a, b)}
        if not assumed:
            return frozenset()
        stats = SkyStats(nonzero=combinations(self.components, 2))
        if s := self.source:
            full = _eb_spectra(s.first, s.second or s.first, stats, s.second is not None, self.cuts)[s.name]
        elif self.pair:
            full = _power_spectrum(*self.pair, stats, cuts=self.cuts)
        else:
            return frozenset(assumed)
        return frozenset(assumed & {frozenset(pair) for pair in full.required_inputs().sky})

    @property
    def head(self) -> str:
        """LaTeX of the left-hand side."""
        return ("D" if self.rest else "C") + r"_{\ell}" + (f"^{{{self.label}}}" if self.label else "")

    def latex(self, expand=False, multiline=True) -> str:
        """LaTeX of the formula. With expand=True, sky spectra are written in TT, EE, BB, …."""
        from .render import spectrum_latex

        return spectrum_latex(self, expand, multiline)

    # ---- orders in small quantities (`spinspec.orders`)
    def truncate(self, n, *small) -> "PowerSpectrum":
        """The formula with only the terms up to order n in the small quantities. Example: cl.truncate(2, rho, g)

        Give the small quantities as `Coeff` symbols; the order is the sum of their powers. Repeat it to cut each quantity
        at its own order: cl.truncate(2, rho).truncate(1, g). Warns if the expansion of the signal is too short for order n.
        """
        return self._cut(0, n, small)

    def order(self, k, *small) -> "PowerSpectrum":
        """The formula with only the terms of exactly order k in the small quantities. Example: cl.order(1, rho, g)"""
        orders.check_kernels(orders.small_symbols(small, *self._estimates()), *self._estimates())
        return self._cut(k, k, small)

    def complete_order(self, *small):
        """The order in the small quantities up to which the formula is at least complete; math.inf if nothing was dropped.

        It depends only on where the expansion of the signal was cut, and refers to the formula before `truncate` or `order`.
        If the dropped terms happen to have no effect, the formula may be complete to a higher order.
        """
        return orders.complete(*self._factors(), orders.small_symbols(small, *self._estimates()))

    def _estimates(self):
        """The estimators used in the derivation."""
        if self.source is None:
            return self.pair
        return tuple(x for pair in self.source.maps for x in pair if x is not None)

    def _factors(self):
        """The two estimators behind this C_ℓ."""
        if self.source is None:
            return self.pair
        maps = self.source.maps
        return tuple(temp if x == "T" else pol for x, (pol, temp) in zip(self.source.name, (maps[0], maps[-1])))

    def _cut(self, low, high, small):
        orders.check_order(high)
        if self.rest:
            raise ValueError("cut before decouple(): cl.truncate(2, rho).decouple()")
        symbols = orders.small_symbols(small, *self._estimates())
        orders.warn_if_incomplete(high, orders.complete(*self._factors(), symbols), symbols, 4)
        cuts = (*self.cuts, orders.Cut(symbols, low, high))
        if s := self.source:
            if cuts not in self._cut_families:
                self._cut_families[cuts] = _eb_spectra(s.first, s.second or s.first, self.stats, s.second is not None, cuts)
            return self._cut_families[cuts][s.name]
        return _power_spectrum(*self.pair, self.stats, self.label, cuts)

    def compact(self):
        """A short form, in terms of E and B of the scan fields and the parity of ℓ1+ℓ2+ℓ (only for results of `eb_spectra`)."""
        from .compact import CompactSpectrum

        if self.source is None:
            raise ValueError("compact() only works on results of eb_spectra")
        return CompactSpectrum(self)

    def decouple(self):
        """Recover the original C_ℓ from the C_ℓ of a map with a `Mask`. Only for results of `eb_spectra`."""
        from .mask import Decoupled

        return Decoupled(self)

    def _repr_latex_(self):
        return f"$\\displaystyle {self.latex()}$"

    def evaluate(self, lmax, coeffs=None, sky=None, scan=None, method="fast"):
        """Numerical value of the formula, with scan fields given as coefficients h_lm. See `spinspec.numeric.evaluate`."""
        from .numeric import evaluate

        return evaluate(self, lmax, coeffs or {}, sky or {}, scan or {}, method)

    def evaluate_maps(self, lmax, coeffs=None, sky=None, maps=None, **options):
        """Numerical value of the formula, with scan fields given as HEALPix maps. See `spinspec.numeric.evaluate_maps`."""
        from .numeric import evaluate_maps

        return evaluate_maps(self, lmax, coeffs or {}, sky or {}, maps or {}, **options)


def _sides(x: Expr):
    """[(Side, coefficient)]. Terms with the same fields that differ only in ℓ-dependent coefficients share one Side."""
    groups = {}
    for (scan, sky, filt), c in x.terms.items():
        if sky is None and filt != 1:
            raise ValueError(f"an ell-dependent coefficient multiplies a term without a sky field: {x!r}")
        groups.setdefault((scan, sky), []).append((filt, c))
    varying = {LL, *(s for s, (_, _, dep) in x.symbols.items() if dep)}
    out = []
    for (scan, sky), terms in groups.items():
        filt, c = terms[0] if len(terms) == 1 else _split_filter(sum(f * c for f, c in terms), varying)
        out.append((Side(scan, sky, filt), c))
    return out


def _split_filter(x, varying):
    """Split x into (factor that depends on ℓ, factor that does not). `varying` are the ℓ-dependent symbols."""
    factors = sp.Mul.make_args(sp.factor(x))
    parts = [[f for f in factors if bool(f.free_symbols & varying) == dep] for dep in (True, False)]
    return sp.expand(sp.Mul(*parts[0])), sp.Mul(*parts[1])


def _check_names(*exprs) -> dict[str, Component]:
    """Check that the names of fields, coefficients and components do not clash. Returns the sky components."""
    seen, components = {}, {}
    for x in exprs:
        for scan, sky, _ in x.terms:
            for f in (*scan, *((sky,) if sky else ())):
                if seen.setdefault(f.name, f.atom) != f.atom:
                    hint = '. For two maps, give their K different names: map_make(..., name="K2")'
                    raise ValueError(f"two fields share the name {f.name!r} but have different definitions"
                                     + (hint if getattr(f.atom, "rule", None) else ""))
            for c in sky.components if sky else ():
                if components.setdefault(c.name, c).odd != c.odd:
                    raise ValueError(f"the fields disagree on the parity of component {c.name!r}; set it with Sky(..., odd=...)")
        for full, *_ in x.symbols.values():
            if full in seen:
                raise ValueError(f"a field and a coefficient share the name {full!r}")
    return components


def power_spectrum(x, y=None, stats=None, label="") -> PowerSpectrum:
    """C_ℓ = 1/(2ℓ+1) Σ_m ⟨x_ℓm y*_ℓm⟩. Without y, the auto-spectrum of x."""
    x = as_expr(x)
    y = x if y is None else as_expr(y)
    stats = stats or SkyStats()
    stats.check(_check_names(x, y))
    return _power_spectrum(x, y, stats, label)


def _power_spectrum(x, y, stats, label="", cuts=()) -> PowerSpectrum:
    components, symbols = _check_names(x, y), _merge(x, y)
    auto = x == y
    first, second = ([(a, c, k) for k, part in orders.split(e, cuts) for a, c in _sides(part)] for e in (x, y))

    found: dict[tuple[Side, Side], sp.Expr] = {}
    for a, ca, j in first:
        for b, cb, k in second:
            if not orders.kept(cuts, j, k):
                continue
            if (a.sky is None) != (b.sky is None):
                continue  # sky fields have zero mean
            if a.sky and not stats.spectrum(a.sky, b.sky):
                continue
            if bool(a.scan) != bool(b.scan) and a.scan_spin + b.scan_spin != 0:
                continue  # correlating with H = 1 leaves only ℓ1 = 0, which a field with spin does not have
            c = ca * sp.conjugate(cb)
            if auto and a == b:
                if j > k:
                    continue  # for terms of different order, (j, k) and (k, j) are added to make them real
                c = _abs2(ca) if j == k else 2 * _part(c, "re")
            # C^{ab} = (-1)^{s+t} C^{b̄ā}
            key, other = (a, b), (b.conjugate(), a.conjugate())
            if other != key and (other in found or (key not in found and _cost(*other) < _cost(*key))):
                key, c = other, parity(a.spin + b.spin) * c
            found[key] = found.get(key, 0) + c

    pieces, done = [], set()
    for (a, b), c in found.items():
        if (a, b) in done or sp.expand(c) == 0:
            continue
        part = ""
        if auto and a != b:
            for partner in ((b, a), (a.conjugate(), b.conjugate())):
                # (a,b) and (b,a) are complex conjugates
                if partner != (a, b) and partner in found:
                    sign = 1 if partner == (b, a) else parity(a.spin + b.spin)
                    if sp.expand(sign * found[partner] - sp.conjugate(c)) == 0:
                        done.add(partner)
                        c, part = 2 * c, "re"
                        break
        piece = _simplify(Piece(a, b, c, part), stats)
        if piece is not None:
            pieces.append(piece)
    if cuts:
        pieces = _join_filters(pieces, {LL, *(s for s, (_, _, dep) in symbols.items() if dep)})
    out = PowerSpectrum(pieces, symbols, stats, components, label, lmin=max(abs(x.spin or 0), abs(y.spin or 0)), cuts=cuts)
    out.pair = x, y
    return out


def _join_filters(pieces, varying):
    """In a cut formula, join terms that differ only in an ℓ-dependent factor: 1 and -ρ²ℓ(ℓ+1)/2 → 1 - ρ²ℓ(ℓ+1)/2."""
    groups = {}
    for p in pieces:
        groups.setdefault((p.a.scan, p.a.sky, p.b.scan, p.b.sky, p.part), []).append(p)
    out = []
    for p, *others in groups.values():
        if others:
            total = sum(q.coef * q.a.filt * sp.conjugate(q.b.filt) for q in (p, *others))
            filt, coef = _split_filter(total, varying)
            p = replace(p, a=replace(p.a, filt=filt), b=replace(p.b, filt=sp.Integer(1)), coef=coef)
        if p.coef != 0:
            out.append(p)
    return out


def _abs2(c):
    """|c|^2. For c = Σ_k A_k e^{iθ_k}, it is written Σ A_k^2 + 2 Σ A_j A_k cos(θ_j - θ_k)."""
    terms = sp.Add.make_args(c)
    out = sum(sp.Abs(t) ** 2 for t in terms)
    for i, t in enumerate(terms):
        out += sum(2 * sp.re(t * sp.conjugate(u)) for u in terms[i + 1:])
    return sp.Abs(c) ** 2 if out.has(sp.re, sp.im) else out


def _simplify(p: Piece, stats) -> Piece | None:
    """If all but the coefficient is real, move Re or Im onto the coefficient. None if the term vanishes."""
    real = (
        p.part
        and p.scan_is_real()
        and p.kind not in ("mean", "fixed")
        and (p.a.filt * sp.conjugate(p.b.filt)).is_real
        and all(c.is_real for c in stats.spectrum(p.a.sky, p.b.sky).values())
    )
    if real:
        c = _part(p.coef, p.part)
        if not c.has(sp.re, sp.im):
            p = replace(p, coef=c, part="")
    return p if sp.expand(p.coef) != 0 else None


def _part(c, part):
    if not part:
        return c
    f = sp.re if part == "re" else sp.im
    # combine e^{ix} e^{iy} into e^{i(x+y)}; otherwise it does not turn into cos or sin
    return sp.Add(*[f(sp.powsimp(t, combine="exp")) for t in sp.Add.make_args(sp.expand(c))])


# ---------------------------------------------------------------- splitting into E and B


def eb_spectra(pol, temp=None, stats=None, other=None) -> dict[str, PowerSpectrum]:
    """Split an estimator with spin, P̂ = -(Ê + iB̂), into EE, BB and EB (and TT, TE, TB, given a real T̂).

    The spin s of P̂ can be any positive integer, not only 2.

    For the cross-spectrum of two maps, pass the second one as `other`: eb_spectra(m1.P, m1.T, other=(m2.P, m2.T)).
    The second letter then refers to the second map, so EB (E of the first, B of the second) differs from BE. Quantities of
    the second map are written with a prime.

        C^{P̂P̂'}  = EE + BB + i(BE - EB),   C^{P̂P̂'*} = (-1)^{s'} [EE - BB + i(BE + EB)]
        C^{T̂P̂'}  = -(TE - i TB),           C^{P̂T̂'}  = -(ET + i BT)
    """
    first = _estimates(pol, temp)
    second = first if other is None else _estimates(*other) if isinstance(other, (tuple, list)) else _estimates(other)
    stats = stats or SkyStats()
    stats.check(_check_names(*(x for x in (*first, *second) if x is not None)))
    return _eb_spectra(first, second, stats, other is not None)


def _eb_spectra(first, second, stats, cross, cuts=()) -> dict[str, PowerSpectrum]:
    (P1, T1), (P2, T2) = first, second
    half, one = sp.Rational(1, 2), sp.Integer(1)
    sign = half * parity(P2.spin)  # the coefficients of the conjugate of a field of spin s are -(-1)^s (E - iB)
    spectrum = lambda x, y: _power_spectrum(x, y, stats, cuts=cuts)
    pp, pc = spectrum(P1, P2), spectrum(P1, P2.conj())
    recipe = {}
    if T1 is not None and T2 is not None:
        recipe["TT"] = [(spectrum(T1, T2), one, "re" if cross else "")]
    if not cross:  # C_ℓ between P̂ and itself is real, and EB = BE
        recipe |= {"EE": [(pp, half, ""), (pc, sign, "re")], "BB": [(pp, half, ""), (pc, -sign, "re")], "EB": [(pc, sign, "im")]}
    else:
        recipe |= {
            "EE": [(pp, half, "re"), (pc, sign, "re")],
            "BB": [(pp, half, "re"), (pc, -sign, "re")],
            "EB": [(pp, -half, "im"), (pc, sign, "im")],
            "BE": [(pp, half, "im"), (pc, sign, "im")],
        }
    if T1 is not None:
        tp = spectrum(T1, P2)
        recipe |= {"TE": [(tp, -one, "re")], "TB": [(tp, one, "im")]}
    if cross and T2 is not None:
        pt = spectrum(P1, T2)
        recipe |= {"ET": [(pt, -one, "re")], "BT": [(pt, -one, "im")]}
    out = {}
    for name, parts in recipe.items():
        label = "".join(rf"\hat{{{x}}}" for x in name) + ("'" if cross else "")
        lmin = max(0 if x == "T" else p.spin for x, p in zip(name, (P1, P2)))
        source = SpectrumSource(name, first, second if cross else None)
        out[name] = _combine(parts, stats, label, lmin, source, cuts)
    shared = {}
    for x in out.values():
        x.family, x._cut_families = out, shared
    return out


def _estimates(pol, temp=None):
    """(P̂, T̂). T̂ may be None."""
    pol = as_expr(pol)
    if pol.spin is None or pol.spin < 1:
        raise SpinError(f"only positive spin can be split into E and B (got {pol.spin}; if negative, pass conj(x))")
    if temp is not None:
        temp = as_expr(temp)
        if temp != temp.conj():
            raise ValueError("T̂ must be a real field")
    return pol, temp


def _combine(parts, stats, label, lmin, source, cuts) -> PowerSpectrum:
    pieces, direct, symbols, components = [], {}, {}, {}
    for spectrum, weight, part in parts:
        symbols.update(spectrum.symbols)
        components.update(spectrum.components)
        for p in spectrum.pieces:
            if part == "im" and p.part:
                continue  # Re[…] and Im[…] are real
            p = _simplify(replace(p, coef=weight * p.coef, part=p.part or part), stats)
            if p is None:
                continue
            if p.kind != "direct":
                pieces.append(p)
                continue
            for pair, r in stats.spectrum(p.a.sky, p.b.sky).items():
                c = _part(p.coef * r * p.a.filt * sp.conjugate(p.b.filt), p.part) * p.weight
                direct[pair] = sp.expand(direct.get(pair, 0) + c)
    direct = {k: c for k, c in direct.items() if sp.expand(c) != 0}
    return PowerSpectrum(pieces, symbols, stats, components, label, direct, lmin, source, cuts=cuts)
