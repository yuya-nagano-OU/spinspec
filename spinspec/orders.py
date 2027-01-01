"""Orders in small quantities: cut an expression at an order, and find the order up to which a cut expansion is complete.

Write every small quantity s, … as t s. The order is the power of t: if ρ and g are small, both ρ² and ρg are of order 2.
Coefficients such as e^{iΔ} are expanded around t = 0.

A signal whose expansion was cut remembers the sizes of the dropped terms (`Expr.omitted`). `displace` and `shift_hwp`
record them; for an expansion made by hand, add O(…). They survive sums, products, averages and map-making.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import combinations_with_replacement, count, islice

import sympy as sp

from .algebra import ONE, Expr, _merge, as_expr, without_zeros

#: the symbol that counts orders. It is positive, so it comes out of conjugates and absolute values
t = sp.Symbol("t", positive=True)
#: how far to look for the lowest order. A coefficient that vanishes up to here is taken to start at this order
HIGHEST = 12


def O(x) -> Expr:
    """The size of the terms dropped from an expansion. Add it to a signal or expression: d = ideal + g*T + O(g**2)

    Its value is 0 and it does not change the formula. `complete_order` and `truncate` use it to find the complete orders.
    """
    x = as_expr(x)
    if x is NotImplemented or any(scan or sky for scan, sky, _ in x.terms):
        raise TypeError("O takes the size of the dropped terms as a formula of coefficients: O(rho**2)")
    return Expr({}, x.symbols, frozenset(c * filt for (*_, filt), c in x.terms.items() if (c * filt).free_symbols))


# ---------------------------------------------------------------- small quantities


def small_symbols(small, *exprs) -> tuple[sp.Symbol, ...]:
    """The symbols of the `Coeff`s given as small. One that appears nowhere in the expressions is taken to be a mistake."""
    if not small:
        raise TypeError("name the small quantities: truncate(2, rho, g)")
    out = []
    for x in small:
        symbol = next((s for s in getattr(x, "symbols", ()) if x == _letter(s, x.symbols)), None)
        if symbol is None:
            raise TypeError(f"a small quantity must be a symbol made with Coeff(...) (got {x!r})")
        for e in exprs:
            _merge(e, x)  # an error if a symbol of the same name has another definition
        if not any(symbol in e.symbols or any(symbol in c.free_symbols for c in e.omitted) for e in exprs):
            raise ValueError(f"{x.name!r} does not appear in the expression (is the detector number det right?)")
        out.append(symbol)
    return tuple(dict.fromkeys(out))


def _letter(symbol, symbols) -> Expr:
    """The expression for a single symbol made with `Coeff`."""
    ell = symbols[symbol][2]
    return Expr({((), None, symbol if ell else ONE): ONE if ell else symbol}, symbols)


def check_kernels(small, *exprs):
    """If small quantities enter the definition of K (the angle of `h.rotate(Delta)`), orders inside K cannot be separated."""
    rules = {f.atom.rule for x in exprs for scan, *_ in x.terms for f in scan if f.atom.rule}
    if any(d.angle.free_symbols & set(small) for r in rules for d in r.system.detectors):
        raise ValueError("the definition of K contains a small quantity (such as the angle of h.rotate), so a single order "
                         "cannot be extracted; truncate still works")


# ---------------------------------------------------------------- expansion


def _coefficients(c, small):
    """The coefficients of order 0, 1, … in the expansion of c in t."""
    c = c.subs({s: t * s for s in small}, simultaneous=True)
    for k in count(1):
        value = c.subs(t, 0)
        if value.has(sp.nan, sp.zoo, sp.oo):
            raise ValueError(f"cannot expand: a term is divided by a small quantity ({', '.join(map(str, small))})")
        yield value
        c = c.diff(t) / k


def _degree(filt, small) -> int:
    """The order of a product of ℓ-dependent coefficients."""
    return sum(n for f in sp.Mul.make_args(filt) for b, n in [f.as_base_exp()] if b.free_symbols & set(small))


def lowest(c, small):
    """The lowest order of a nonzero coefficient c."""
    if not c.free_symbols & set(small):
        return 0
    first = enumerate(islice(_coefficients(c, small), HIGHEST))
    return next((k for k, x in first if without_zeros(x) != 0), HIGHEST)


def homogeneous(x: Expr, small, n) -> list[Expr]:
    """The parts of x of order 0, 1, …, n."""
    parts = [{} for _ in range(n + 1)]
    for (scan, sky, filt), c in x.terms.items():
        start = _degree(filt, small)
        for k, value in zip(range(start, n + 1), _coefficients(c, small)):
            parts[k][scan, sky, filt] = value
    return [Expr(p, x.symbols, x.omitted) for p in parts]


# ---------------------------------------------------------------- complete orders


def missing(x: Expr, small):
    """The lowest order among the terms dropped from x; infinity if none. An O(…) without small quantities is another
    approximation and is not counted."""
    return min((lowest(c, small) for c in x.omitted if c.free_symbols & set(small)), default=math.inf)


def complete(x: Expr, y: Expr, small):
    """The order up to which the product of x and y* is complete. A dropped term enters times the other's lowest order."""
    start = [min((_degree(filt, small) + lowest(c, small) for (*_, filt), c in e.terms.items()), default=math.inf) for e in (x, y)]
    return min(missing(x, small) + start[1], missing(y, small) + start[0]) - 1


def warn_if_incomplete(n, through, small, stacklevel):
    if n > through:
        names = ", ".join(map(str, small))
        warnings.warn(f"the terms of order {n} in {names} may be incomplete: the expansion of the signal was cut, and only "
                      f"orders up to {through} are certain to be complete (for displace, use a larger order)",
                      stacklevel=stacklevel)


# ---------------------------------------------------------------- cutting expressions


@dataclass(frozen=True)
class Cut:
    """Keep the terms of C_ℓ from order `low` to order `high` in `small`."""

    small: tuple[sp.Symbol, ...]
    low: int
    high: int


def split(x: Expr, cuts) -> list[tuple[tuple[int, ...], Expr]]:
    """Split x into parts of definite order for each of `cuts`: [(orders, expression)]; [((), x)] without cuts."""
    parts = [((), x)]
    for cut in cuts:
        parts = [((*ks, k), y) for ks, p in parts for k, y in enumerate(homogeneous(p, cut.small, cut.high)) if y.terms]
    return parts


def kept(cuts, j, k) -> bool:
    """Is the product of terms with orders j and k kept?"""
    return all(c.low <= a + b <= c.high for c, a, b in zip(cuts, j, k))


def check_order(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"the order must be a non-negative integer: truncate(2, rho) (got {n!r})")


def truncate_expr(x: Expr, n, small) -> Expr:
    out = sum(homogeneous(x, small, n), Expr({}, x.symbols, x.omitted))
    if not (x - out).terms:
        return x
    dropped = frozenset(sp.Mul(*m) for m in combinations_with_replacement(small, n + 1))
    return Expr(out.terms, x.symbols, x.omitted | dropped)
