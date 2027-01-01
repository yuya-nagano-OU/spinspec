"""Symbols (Sky, Scan, Coeff) and the normal form of an expression.

An expression is a sum of terms "coefficient × scan fields × sky field":

    Expr.terms = { (product of scan fields, sky field, ell-dependent coefficient) : coefficient (SymPy) }

Spins add in a product, change sign under complex conjugation, and must agree in a sum. SymPy only handles coefficients.

Derivatives ð, ð̄ of a sky field are always reduced to ð^k S or ð̄^k S. A pair of ð and ð̄ becomes a polynomial in ℓ(ℓ+1):

    ð̄ð S = -(ℓ-s)(ℓ+s+1) S,    ðð̄ S = -(ℓ+s)(ℓ-s+1) S       (S has spin s)
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from functools import lru_cache

import sympy as sp


class SpinError(ValueError):
    """Terms of different spin were added."""


# ---------------------------------------------------------------- what a symbol holds


@dataclass(frozen=True)
class Component:
    """A sky component such as T, E or B, with the conjugation rule of a real field. `odd`: odd parity (like B)."""

    name: str
    latex: str
    odd: bool


@dataclass(frozen=True)
class SkyAtom:
    """A sky field. `response` is its response to the components.

    a_lm = Σ_X response[X] a^X_lm
    """

    name: str
    spin: int
    real: bool
    latex: str
    response: tuple[tuple[Component, sp.Expr], ...]


@dataclass(frozen=True)
class ScanAtom:
    """A scan field. `m` labels the HWP angle and does not count as spin on the sphere.

    `rule` defines a field that is determined by other scan fields (only the K of map-making, `map_making.Kernel`).
    `mask` marks a weight applied to the map (`Mask`).
    """

    name: str
    spin: int
    real: bool
    latex: str
    latex_conj: str
    m: int = 0
    rule: object = None
    mask: bool = False


def parity(n) -> int:
    """(-1)^n as an integer, also for negative n (Python's (-1) ** -2 is a float)."""
    return -1 if n % 2 else 1


#: the symbol for ℓ(ℓ+1)
LL = sp.Symbol("ell(ell+1)", positive=True)


@dataclass(frozen=True)
class Factor:
    """A symbol or its complex conjugate. A sky field carries ð applied `eth` times (ð̄ applied -eth times if negative)."""

    atom: SkyAtom | ScanAtom
    conj: bool = False
    eth: int = 0

    @property
    def name(self) -> str:
        return self.atom.name

    @property
    def base_spin(self) -> int:
        """The spin before differentiation."""
        return -self.atom.spin if self.conj else self.atom.spin

    @property
    def spin(self) -> int:
        return self.base_spin + self.eth

    def conjugate(self) -> "Factor":
        return Factor(self.atom, not (self.conj or self.atom.real), -self.eth)  # (ðS)* = ð̄ S*

    @property
    def latex(self) -> str:
        if not self.conj:
            base = self.atom.latex
        elif isinstance(self.atom, ScanAtom):
            base = self.atom.latex_conj
        else:
            base = _star(self.atom.latex)
        if not self.eth:
            return base
        power = f"^{{{abs(self.eth)}}}" if abs(self.eth) > 1 else ""
        return (r"\eth" if self.eth > 0 else r"\bar{\eth}") + power + " " + base

    @property
    def components(self) -> tuple[Component, ...]:
        return tuple(x for x, _ in self.atom.response)

    @property
    def response(self) -> dict[str, sp.Expr]:
        """{component name: response}, the part that does not depend on ℓ. Conjugation: r → (-1)^s r*; each ð̄: a factor -1."""
        r = {x.name: c for x, c in self.atom.response}
        if self.conj:
            r = {x: parity(self.atom.spin) * sp.conjugate(c) for x, c in r.items()}
        return {x: parity(self.eth) * c for x, c in r.items()} if self.eth < 0 else r

    @property
    def weight(self) -> sp.Expr:
        """The ℓ-dependent part of the response (positive): the product of √((ℓ-j)(ℓ+j+1)) = √(ℓ(ℓ+1)-j(j+1)) from ð and ð̄."""
        low, high = sorted((self.base_spin, self.spin))
        return sp.Mul(*[sp.sqrt(LL - j * (j + 1)) for j in range(low, high)])

    def differentiate(self, step) -> tuple["Factor", sp.Expr]:
        """(field, coefficient) after applying ð (step = 1) or ð̄ (step = -1)."""
        s = self.spin
        back = self.eth * step < 0  # forms a pair ðð̄ or ð̄ð
        return Factor(self.atom, self.conj, self.eth + step), s * (s + step) - LL if back else ONE

    @property
    def is_mask(self) -> bool:
        return isinstance(self.atom, ScanAtom) and self.atom.mask

    def sort_key(self):
        return (not self.is_mask, self.atom.name, self.atom.spin, self.conj, self.eth)


ONE = sp.Integer(1)


def _default_latex(name: str) -> str:
    """LaTeX made from a name. What follows _ goes into one subscript: P_dust → P_{\\mathrm{dust}}"""
    head, _, tail = name.partition("_")
    if not (head and tail) or any(c in name for c in "\\{}^$"):
        return name
    words = (rf"\mathrm{{{x}}}" if len(x) > 1 and x.isalpha() else x for x in tail.split("_"))
    return rf"{head}_{{{','.join(words)}}}"


def _star(latex: str) -> str:
    return "{" + latex + "}^{*}" if "^" in latex or "_" in latex else latex + "^{*}"


# ---------------------------------------------------------------- expressions


def _number(x):
    """Turn a number into an exact SymPy number (0.1 → 1/10, 1j → I)."""
    if isinstance(x, sp.Basic):
        return x
    if isinstance(x, numbers.Integral):
        return sp.Integer(int(x))
    if isinstance(x, numbers.Real):
        return sp.Rational(repr(float(x)))
    if isinstance(x, numbers.Complex):
        return _number(x.real) + sp.I * _number(x.imag)
    return None


@lru_cache(maxsize=10000)
def _approximate(x) -> complex:
    return complex(x)


def is_zero_sum(parts) -> bool:
    """Is this sum of numbers 0? Sums like 1 + e^{2πi/3} + e^{4πi/3} do not expand to 0, so their value is checked."""
    values = [_approximate(x) for x in parts]
    if abs(sum(values)) > 1e-9 * sum(map(abs, values)):
        return False
    return abs(sp.N(sp.Add(*parts), 30)) <= 1e-25 * sum(map(abs, values))


def _phase_sums(flat) -> dict:
    """{product of symbols: [(number in front, term), …]} of an expanded sum, if it has phases like e^{iπ/3}. Otherwise empty."""
    if not flat.is_Add or all(x.free_symbols for x in flat.atoms(sp.exp, sp.Pow)):
        return {}
    groups = {}
    for term in flat.args:
        factors = sp.Mul.make_args(term)
        number = sp.Mul(*[x for x in factors if x.is_number])
        groups.setdefault(tuple(x for x in factors if not x.is_number), []).append((number, term))
    return groups


def without_zeros(c):
    """The coefficient c without the parts that vanish. The form of the other parts is kept."""
    flat = sp.expand(c)
    if flat == 0:
        return flat
    groups = _phase_sums(flat)
    zero = {k for k, parts in groups.items() if len(parts) > 1 and is_zero_sum([x for x, _ in parts])}
    return sp.Add(*[t for k, parts in groups.items() if k not in zero for _, t in parts]) if zero else c


def with_merged_phases(c):
    """Add up the phases in front of the same symbols, where that is shorter: g e^{iπ/3} + g e^{-iπ/3} → g."""
    terms, changed = [], False
    for letters, parts in _phase_sums(sp.expand(c)).items():
        x = sp.Add(*[number for number, _ in parts])
        value = sp.expand(sp.expand_complex(x)) if len(parts) > 1 else x
        shorter = sp.count_ops(value) < sp.count_ops(x)
        terms += [value * sp.Mul(*letters)] if shorter else [t for _, t in parts]
        changed = changed or shorter
    return sp.Add(*terms) if changed else c


def _integer(x, what):
    """Check that a spin or an index (n, m) has no fractional part before making it an int."""
    try:
        value = int(x)
        if x == value:
            return value
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{what} must be an integer (got {x!r})")


class Expr:
    """A sum of terms. Supports + - * / ** and conj()."""

    def __init__(self, terms=None, symbols=None, omitted=frozenset()):
        self.terms = {k: c for k, c in ((k, without_zeros(c)) for k, c in (terms or {}).items()) if c != 0}
        #: SymPy symbol → (internal name, LaTeX, depends on ℓ?)
        self.symbols = symbols or {}
        #: sizes of the terms dropped when an expansion was cut (SymPy expressions). See `spinspec.orders`
        self.omitted = omitted
        spins = {_key_spin(k) for k in self.terms}
        if len(spins) > 1:
            shown = " + ".join(f"[spin {_key_spin(k)}] {_key_text(k)}" for k in self.terms)
            raise SpinError(f"cannot add terms of different spin: {shown}")
        #: the spin of the expression; None for the expression 0
        self.spin = spins.pop() if spins else None

    # ---- arithmetic
    def __add__(self, other):
        other = as_expr(other)
        if other is NotImplemented:
            return other
        terms = dict(self.terms)
        for k, c in other.terms.items():
            terms[k] = terms.get(k, 0) + c
        return Expr(terms, _merge(self, other), self.omitted | other.omitted)

    def __mul__(self, other):
        other = as_expr(other)
        if other is NotImplemented:
            return other
        terms = {}
        for k1, c1 in self.terms.items():
            for k2, c2 in other.terms.items():
                k = _multiply(k1, k2)
                terms[k] = terms.get(k, 0) + c1 * c2
        return Expr(terms, _merge(self, other), self.omitted | other.omitted)

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = as_expr(other)
        return other if other is NotImplemented else self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        other = as_expr(other)
        if other is NotImplemented:
            return other
        if set(other.terms) != {((), None, ONE)}:
            raise ValueError("can only divide by a number or a coefficient that does not depend on ell")
        return self * Expr({((), None, ONE): 1 / other.terms[(), None, ONE]}, other.symbols, other.omitted)

    def __rtruediv__(self, other):
        return as_expr(other) / self

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("the power must be a non-negative integer")
        out = as_expr(1)
        for _ in range(n):
            out = out * self
        return out

    def conj(self) -> "Expr":
        """Complex conjugate. The spin changes sign."""
        terms = {}
        for (scan, sky, filt), c in self.terms.items():
            k = (
                _sorted(f.conjugate() for f in scan),
                sky.conjugate() if sky else None,
                sp.conjugate(filt),
            )
            terms[k] = terms.get(k, 0) + sp.conjugate(c)
        return Expr(terms, self.symbols, self.omitted)

    conjugate = conj

    def evaluate_pixel(self, *, coeffs=None, fields=None):
        """Value of an expression without derivatives and ℓ dependence. `fields` holds the sky and scan fields by name.

        Example: m.P.evaluate_pixel(coeffs={"g": 0.1}, fields={"T": t, "P": q + 1j*u, **K})
        Values may be those of one pixel, or arrays over pixels.
        """
        from .pixel import evaluate_pixel

        return evaluate_pixel(self, coeffs or {}, fields or {})

    # ---- orders in small quantities (`spinspec.orders`)
    def order(self, k, *small) -> "Expr":
        """The part of exactly order k in the small quantities. Example: m.P.order(1, rho, g)"""
        from . import orders

        orders.check_order(k)
        small = orders.small_symbols(small, self)
        orders.check_kernels(small, self)
        orders.warn_if_incomplete(k, orders.missing(self, small) - 1, small, 3)
        return orders.homogeneous(self, small, k)[k]

    def truncate(self, n, *small) -> "Expr":
        """The terms up to order n in the small quantities. Example: m.P.truncate(1, rho, g)"""
        from . import orders

        orders.check_order(n)
        small = orders.small_symbols(small, self)
        orders.warn_if_incomplete(n, orders.missing(self, small) - 1, small, 3)
        return orders.truncate_expr(self, n, small)

    def complete_order(self, *small):
        """The order in the small quantities up to which the expression is complete; math.inf if nothing was dropped."""
        from . import orders

        return orders.missing(self, orders.small_symbols(small, self)) - 1

    def __eq__(self, other):
        other = as_expr(other)
        if other is NotImplemented:
            return other
        if self.terms and other.terms and self.spin != other.spin:
            return False
        return not (self - other).terms

    __hash__ = None

    # ---- display
    @property
    def name(self) -> str:
        """The internal name of an expression that is a single symbol (the key for passing its value)."""
        if len(self.terms) == 1:
            ((scan, sky, filt), c), = self.terms.items()
            if sky is None and filt == 1 and not scan and c in self.symbols:
                return self.symbols[c][0]
            if sky is None and not scan and c == 1 and filt in self.symbols:
                return self.symbols[filt][0]
            if c == 1 and filt == 1 and (len(scan) == 1) != (sky is not None):
                f = sky or scan[0]
                if not (f.conj or f.eth):
                    return f.atom.name
        raise ValueError(f"not a single symbol (for a conjugate or derivative, use the original symbol): {self!r}")

    def __repr__(self):
        return " + ".join(f"({c})*{_key_text(k)}" for k, c in self.terms.items()) or "0"

    def latex(self) -> str:
        from .render import expr_latex

        return expr_latex(self)

    def _repr_latex_(self):
        return f"$\\displaystyle {self.latex()}$"


def _sorted(factors):
    return tuple(sorted(factors, key=Factor.sort_key))


def _key_spin(key):
    scan, sky, _ = key
    return sum(f.spin for f in scan) + (sky.spin if sky else 0)


def _key_text(key):
    scan, sky, filt = key
    names = [("ð" if f.eth > 0 else "ð̄") * abs(f.eth) + f.atom.name + ("*" if f.conj else "")
             for f in (*scan, *((sky,) if sky else ()))]
    return "·".join(([str(filt)] if filt != 1 else []) + names) or "1"


def _multiply(k1, k2):
    (scan1, sky1, f1), (scan2, sky2, f2) = k1, k2
    if sky1 and sky2:
        raise ValueError("products of sky fields are not supported (expressions must be linear in the sky fields)")
    for (_, sky, f), (scan, _, _) in ((k1, k2), (k2, k1)):
        if f != 1 and sky is None and scan:
            raise ValueError(
                "multiply an ell-dependent coefficient onto the sky field, before the scan field: "
                "h*(b*T), not b*h*T"
            )
    return _sorted((*scan1, *scan2)), sky1 or sky2, f1 * f2


def _merge(a, b):
    out = {**a.symbols, **b.symbols}
    defined = {}
    for s, info in (*a.symbols.items(), *b.symbols.items()):
        if defined.setdefault(info[0], (s, info)) != (s, info):
            raise ValueError(f"two coefficients share the name {info[0]!r} but have different definitions")
    return out


def as_expr(x):
    if isinstance(x, Expr):
        return x
    n = _number(x)
    return NotImplemented if n is None else Expr({((), None, ONE): n})


def conj(x):
    """Complex conjugate of a number, an expression or a signal."""
    from .signal_model import SignalModel

    value = x if isinstance(x, SignalModel) else as_expr(x)
    if value is NotImplemented:
        raise TypeError("conj takes a number, an expression or a signal")
    return value.conj()


def eth(x) -> Expr:
    """ð x. Raises the spin by 1 and multiplies a_ℓm by √((ℓ-s)(ℓ+s+1)). x is an expression of sky fields.

    On a field of spin s, ð = -(∂_θ + i ∂_φ / sin θ - s cot θ).
    If x is a signal, ð acts on each component. Their spins rise by 1, so multiply by cis(-psi) to get a signal again:
    eth(d) * cis(-psi).
    """
    return _differentiate(x, 1)


def eth_bar(x) -> Expr:
    """ð̄ x. Lowers the spin by 1 and multiplies a_ℓm by -√((ℓ+s)(ℓ-s+1)). x is an expression of sky fields.

    On a field of spin s, ð̄ = -(∂_θ - i ∂_φ / sin θ + s cot θ). For a signal, use eth_bar(d) * cis(psi).
    """
    return _differentiate(x, -1)


def _differentiate(x, step):
    if hasattr(x, "_each"):  # a signal (SignalModel)
        return x._each(lambda s: _differentiate(s, step))
    x = as_expr(x)
    if x is NotImplemented:
        raise TypeError("ð and ð̄ act on an expression of sky fields or on a signal")
    terms = {}
    for (scan, sky, filt), c in x.terms.items():
        if scan or sky is None:
            raise ValueError(
                "apply ð and ð̄ to the sky field, before multiplying by a scan field: "
                f"h*eth(T), not eth(h*T) (got {x!r})"
            )
        field, weight = sky.differentiate(step)
        for w in sp.Add.make_args(weight):
            number, power = w.as_coeff_Mul()
            k = (scan, field, filt * power)
            terms[k] = terms.get(k, 0) + number * c
    return Expr(terms, x.symbols, x.omitted)


# ---------------------------------------------------------------- making symbols


def Sky(name, spin, real=False, latex=None, response=None, odd=None) -> Expr:
    """A statistically isotropic sky field.

    A real field (spin 0) is its own component. Any other field is expanded as -(E+iB); its components are E and B for
    "P", E_dust and B_dust for "P_dust", and E_name and B_name for other names. To choose the components yourself, pass
    `response={"E_d": -1, "B_d": -1j}`.

    Components of odd parity are taken to be uncorrelated with those of even parity (change this with `SkyStats`).
    B-like components (imaginary response) are odd and the others even. Use `odd` where this is wrong:
    Sky("V", 0, real=True, odd=True) for circular polarization, or odd=["B_d"] for single components.
    """
    spin = _integer(spin, "spin")
    if real and spin != 0:
        raise SpinError("only a field of spin 0 can be real")
    shown = latex or _default_latex(name)
    labels = {}
    if response is None:
        if real:
            response, labels = {name: 1}, {name: shown}
        else:
            suffix = name.removeprefix("P") if name == "P" or name.startswith("P_") else f"_{name}"
            response = {"E" + suffix: -1, "B" + suffix: -1j}
            labels = {x: _component_latex(x[0], name, shown) for x in response}
    response = {x: _number(c) for x, c in response.items()}
    odd = _odd_components(response, odd, real)
    items = tuple((Component(x, labels.get(x) or _default_latex(x), x in odd), c) for x, c in response.items())
    return Expr({((), Factor(SkyAtom(name, spin, bool(real), shown, items)), ONE): ONE})


def _component_latex(letter, name, field):
    """LaTeX of E or B. E^{d} if the field is written P^{d}, and E_{X} if it is not a P."""
    if field.startswith("P") and not field[1:2].isalnum():
        return letter + field[1:]
    return letter if name == "P" else rf"{letter}_{{{field}}}"


def _odd_components(response, odd, real) -> set[str]:
    if isinstance(odd, bool):
        return set(response) if odd else set()
    if odd is not None:
        odd = {odd} if isinstance(odd, str) else set(odd)
        if unknown := odd - set(response):
            raise ValueError(f"odd names {sorted(unknown)}, not components of this field (components: {', '.join(response)})")
        return odd
    if real:
        return {x for x in response if x == "B"}
    if unclear := [x for x, c in response.items() if not (c.is_real or c.is_imaginary)]:
        raise ValueError(f"the response does not fix the parity of {', '.join(unclear)}. List the odd components in odd=[...]"
                         " (odd=False if there are none)")
    return {x for x, c in response.items() if c.is_imaginary}


def Scan(name, spin, real=False, latex=None, m=0, latex_conj=None) -> Expr:
    """A deterministic scan field. `m` labels the HWP angle (it does not count as spin)."""
    spin, m = _integer(spin, "spin"), _integer(m, "m")
    if real and spin != 0:
        raise SpinError("only a field of spin 0 can be real")
    latex = latex or _default_latex(name)
    atom = ScanAtom(name, spin, bool(real), latex, latex_conj or _star(latex), m)
    return Expr({((Factor(atom),), None, ONE): ONE})


def Mask(name="W", latex=None) -> Expr:
    """A mask applied to the map (a weight per pixel): a real scan field of spin 0.

    Multiply the finished maps by it: `eb_spectra(W * m.P, W * m.T)`. It may be 0 and 1, or have smooth edges.
    """
    if name in ("T", "E", "B"):
        raise ValueError(f"a mask cannot be called {name!r}: C^{{{name}{name}}} would look like a sky spectrum")
    latex = latex or _default_latex(name)
    return Expr({((Factor(ScanAtom(name, 0, True, latex, latex, mask=True)),), None, ONE): ONE})


def Coeff(name, real=False, latex=None, det=None, ell=False) -> Expr:
    """A constant coefficient. `det` is the detector number; `ell=True` makes it depend on ℓ.

    In the LaTeX of an ℓ-dependent coefficient, \\ell is replaced by the actual index (default: name_{\\ell}).
    """
    full = name if det is None else f"{name}[{det}]"
    latex = latex or _default_latex(name)
    if det is not None:
        latex = f"{latex}^{{({det})}}"
    if ell and r"\ell" not in latex:
        latex = (f"{{{latex}}}" if "_" in latex else latex) + r"_{\ell}"
    symbol = sp.Symbol(full, real=True) if real else sp.Symbol(full)
    key = ((), None, symbol) if ell else ((), None, ONE)
    return Expr({key: ONE if ell else symbol}, {symbol: (full, latex, bool(ell))})


def phase(k, angle) -> Expr:
    """e^{i k angle}. `angle` is a real coefficient (an angle [rad]). Example: phase(-2, Delta)"""
    angle = as_expr(angle)
    if any(k_ != ((), None, ONE) for k_ in angle.terms):
        raise ValueError("angle must only contain coefficients that do not depend on ell")
    x = angle.terms.get(((), None, ONE), sp.Integer(0))
    if not x.is_real:
        raise ValueError("angle must be real (Coeff(..., real=True))")
    k, constant = _number(k), x.as_independent(*x.free_symbols, as_Add=True)[0]
    if (2 * k * constant / sp.pi).is_Integer:  # pull out multiples of 90° as ±1, ±i
        return Expr({((), None, ONE): sp.exp(sp.I * k * constant) * sp.exp(sp.I * k * (x - constant))}, angle.symbols)
    return Expr({((), None, ONE): sp.exp(sp.I * k * x)}, angle.symbols)


class Orientation:
    """Averages over the scan orientations {}_{n,m}h̃ = ⟨e^{+i(nψ + mφ)}⟩ (the orientation functions of SBM 0.5).

    With h = Orientation("h"), h(2) is a field of spin 2, h(-2) = h(2)* and h(0) = 1.
    φ is the HWP angle; the spin of `h(n, m)` is n alone. Pass `det` to tell detectors apart.

    fast_hwp=True is the limit of a fast HWP: φ is taken to be uniform in every pixel, so h = 0 for m ≠ 0.
    """

    def __init__(self, name="h", latex=r"\tilde{h}", det=None, fast_hwp=False):
        self.name, self.latex, self.det, self.fast_hwp = name, latex, det, bool(fast_hwp)
        self.angle = as_expr(0)

    def rotate(self, angle) -> "Orientation":
        """h of a detector oriented at ψ + angle: h_{n,m} → e^{i n angle} h_{n,m} (HMaps.rotate in SBM)."""
        out = Orientation(self.name, self.latex, self.det, self.fast_hwp)
        out.angle = self.angle + angle
        return out

    def __call__(self, n, m=0) -> Expr:
        n, m = _integer(n, "n"), _integer(m, "m")
        if (n, m) == (0, 0):
            return as_expr(1)
        if m and self.fast_hwp:
            return as_expr(0)
        if n < 0 or (n == 0 and m < 0):
            return self(-n, -m).conj()
        up = "" if self.det is None else f"^{{({self.det})}}"
        det = "" if self.det is None else f"[{self.det}]"
        show = lambda n, m: f"{{}}_{{{n},{m}}}{self.latex}{up}"
        field = Scan(f"{self.name}{det}({n},{m})", n, m=m, latex=show(n, m), latex_conj=show(-n, -m))
        return phase(n, self.angle) * field
