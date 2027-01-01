"""The detector signal d and its average over the scan (same definition as SignalModel in SBM 0.5).

    d(ψ, φ) = Σ_{n,m} S̃_{n,m} e^{-i(nψ + mφ)},      S̃_{-n,-m} = S̃_{n,m}*
    ⟨d e^{+i(nψ + mφ)}⟩ = Σ_{n',m'} h̃_{n-n', m-m'} S̃_{n',m'}

There are two equivalent ways to write d:

    SignalModel({(0, 0): T, (2, 0): P/2})        by components (as in SBM)
    T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)   as a formula

S̃_{n,m} must have spin n (so that the signal does not depend on the choice of coordinate axes).

Use d.displace(rho, psi + chi) for a pointing offset and d.shift_hwp(delta) for an HWP angle error that varies with φ.
"""

from __future__ import annotations

from dataclasses import dataclass

from .algebra import ONE, Expr, Orientation, SpinError, _integer, _number, as_expr, eth, eth_bar, phase
from .orders import O

# ---------------------------------------------------------------- angles


@dataclass(frozen=True, eq=False)
class Angle:
    """nψ + mφ + offset. Supports integer multiples, and sums with angles, numbers and real coefficients."""

    n: int
    m: int
    offset: Expr

    def __add__(self, other):
        if isinstance(other, Angle):
            return Angle(self.n + other.n, self.m + other.m, self.offset + other.offset)
        other = as_expr(other)
        return other if other is NotImplemented else Angle(self.n, self.m, self.offset + other)

    __radd__ = __add__

    def __mul__(self, k):
        k = _number(k)
        if k is None:
            return NotImplemented
        n, m = k * self.n, k * self.m
        if not (n.is_Integer and m.is_Integer):
            raise ValueError(f"ψ and φ can only be multiplied by integers ({k} breaks the periodicity)")
        return Angle(int(n), int(m), k * self.offset)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other


#: detector orientation ψ, measured in the same sense as the polarization angle (as in SBM 0.5)
psi = Angle(1, 0, as_expr(0))
#: HWP angle φ relative to the telescope (as in SBM 0.5)
phi = Angle(0, 1, as_expr(0))


def cis(angle) -> "SignalModel":
    """e^{i angle}. Examples: cis(-2*psi), cis(-2*(psi + Delta))"""
    if not isinstance(angle, Angle):
        raise TypeError("cis, cos and sin take an angle with psi or phi (use phase(k, Delta) for a coefficient alone)")
    return SignalModel._of({(-angle.n, -angle.m): phase(1, angle.offset)})


def Re(x) -> "SignalModel":
    """Real part (x + x*)/2. Example: Re(P * cis(-2*psi))"""
    x = _signal(x)
    return (x + x.conj()) / 2


def cos(angle) -> "SignalModel":
    """Example: cos(4*phi + Delta)"""
    return Re(cis(angle))


def sin(angle) -> "SignalModel":
    return Re(-1j * cis(angle))


# ---------------------------------------------------------------- signals


class SignalModel:
    """The spin components of a signal. Supports + - * /, also with coefficients and other signals.

    In `SignalModel({(n, m): S})`, the component (n, m) also stands for its conjugate (-n, -m). Components given for the
    same or the opposite pair are added. (0, 0) must be real.
    """

    def __init__(self, components):
        total = SignalModel._of({})
        for (n, m), s in components.items():
            n, m = _integer(n, "n"), _integer(m, "m")
            one = SignalModel._of({(n, m): as_expr(s)})
            total = total + (one if (n, m) == (0, 0) else one + one.conj())
        self._s, self.omitted = total._s, total.omitted
        self.check()

    @classmethod
    def _of(cls, components, omitted=frozenset()) -> "SignalModel":
        """A signal with just these components (conjugates are not filled in). Need not be real during a calculation."""
        self = object.__new__(cls)
        #: sizes of the terms dropped when an expansion was cut, without recording from which component
        self.omitted = omitted.union(*(s.omitted for s in components.values()))
        self._s = {k: s for k, s in components.items() if s.terms}
        return self

    def component(self, n, m=0) -> Expr:
        """S̃_{n,m}, or 0 if there is none."""
        s = self._s.get((n, m), as_expr(0))
        return s if s.omitted == self.omitted else s + Expr({}, {}, self.omitted)

    @property
    def couples(self) -> list[tuple[int, int]]:
        """(n, m) of the nonzero components, one of each conjugate pair (n > 0, or n = 0 and m ≥ 0)."""
        return sorted(k for k in self._s if k >= (0, 0))

    def conj(self) -> "SignalModel":
        return SignalModel._of({(-n, -m): s.conj() for (n, m), s in self._s.items()}, self.omitted)

    # ---- arithmetic
    def __add__(self, other):
        other = _signal(other)
        if other is NotImplemented:
            return other
        out = dict(self._s)
        for k, s in other._s.items():
            try:
                out[k] = out[k] + s if k in out else s
            except SpinError as e:
                raise SpinError(f"in component {k}, {e}") from None
        return SignalModel._of(out, self.omitted | other.omitted)

    def __mul__(self, other):
        other = _signal(other)
        if other is NotImplemented:
            return other
        out = SignalModel._of({}, self.omitted | other.omitted)
        for (n, m), s in self._s.items():
            out = out + SignalModel._of({(n + k, m + l): s * t for (k, l), t in other._s.items()})
        return out

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = _signal(other)
        return other if other is NotImplemented else self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        return SignalModel._of({k: s / other for k, s in self._s.items()}, self.omitted)

    def __eq__(self, other):
        other = _signal(other)
        return other if other is NotImplemented else not (self - other)._s

    __hash__ = None

    # ---- reference direction
    def rotate(self, angle) -> "SignalModel":
        """The same signal with ψ + angle as the new ψ: S̃_{n,m} → e^{i n angle} S̃_{n,m}.

        Paired with h.rotate(angle) in `map_make`, it is the signal along the detector's own axis.
        """
        return SignalModel._of({(n, m): phase(n, angle) * s for (n, m), s in self._s.items()}, self.omitted)

    # ---- pointing offsets
    def displace(self, rho, angle, order=1) -> "SignalModel":
        """Signal of a detector whose beam center is offset by rho [rad] in the direction angle = ψ + ….

            d → Σ_{k ≤ order} (1/k!) [-(ρ/2)(e^{-iα} ð + e^{iα} ð̄)]^k d,      α = angle

        Like ψ, α runs from e_θ (south) to e_φ (east). The detector moves straight on the sphere, with its polarization axis.
        An offset fixed in the focal plane is psi + chi; one rotating with the HWP is psi + phi + chi (as in SBM 0.5).
        """
        if not isinstance(angle, Angle) or angle.n != 1:
            raise ValueError("the offset direction must contain psi exactly once: d.displace(rho, psi + chi)")
        rho = as_expr(rho)
        if any(k != ((), None, ONE) for k in rho.terms) or rho != rho.conj():
            raise ValueError("the offset rho must be real and must not depend on ell (Coeff(..., real=True))")
        if not isinstance(order, int) or order < 1:
            raise ValueError("order must be a positive integer")
        up = cis(-angle) * (-rho / 2)
        term = total = self
        for k in range(1, order + 1):
            term = (up * term._each(eth) + up.conj() * term._each(eth_bar)) / k
            total = total + term
        return total + O(rho ** (order + 1))

    def _each(self, f) -> "SignalModel":
        return SignalModel._of({k: f(s) for k, s in self._s.items()}, self.omitted)

    # ---- HWP angle errors
    def shift_hwp(self, delta) -> "SignalModel":
        """The signal when the true HWP angle is φ + δ(φ), expanded to first order in δ.

            d(ψ, φ + δ) → d + δ(φ) ∂_φ d,      the components of ∂_φ d are -i m S̃_{n,m}

        φ is the angle used in the analysis, and also in h. delta [rad] is a formula in φ such as a*cos(2*phi + q), with real
        constant coefficients. Every φ in the original signal is taken to be the true angle, so apply this last, after other
        errors and synchronous signals. For a constant error, write phi + Delta in the signal; that needs no approximation.
        """
        delta = _function_of_phi(delta, "the HWP angle error delta")
        if delta.component(0).terms:
            raise ValueError("the HWP angle error delta has a term that does not depend on phi. For a constant error, write "
                             "phi + Delta in place of phi in the signal (this needs no approximation)")
        slope = SignalModel._of({(n, m): -1j * m * s for (n, m), s in self._s.items()})
        return self + delta * slope + sum(O(a * b) for a in delta._s.values() for b in delta._s.values())

    # ---- averages
    def check(self) -> "SignalModel":
        """Check that this is a valid detector signal: component (n, m) has spin n, and the whole is real."""
        for (n, m), s in self._s.items():
            if s.spin != n:
                raise SpinError(
                    f"component ({n}, {m}) must have spin {n}, but {s!r} has spin {s.spin}"
                    " (the signal would depend on the choice of reference direction)"
                )
        for (n, m), s in self._s.items():
            if self.component(-n, -m) != s.conj():
                raise ValueError(
                    f"the signal d is not real: components ({n}, {m}) and ({-n}, {-m}) are not conjugates"
                    " (is a conjugate term missing, or a real=True on a coefficient?)"
                )
        return self

    def project(self, h=None, n=0, m=0) -> Expr:
        """The average ⟨d e^{+i(nψ + mφ)}⟩ as an expression in the scan fields h_{n,m}.

        h is an `Orientation` (default: Orientation("h")). The simple polarization estimator is P̂ = 2 * d.project(h, 2).
        """
        h = h or Orientation("h")
        if not isinstance(h, Orientation):
            raise TypeError("the first argument is an Orientation: d.project(h, 2)")
        self.check()
        near = sorted(self._s, key=lambda k: (abs(n - k[0]) + abs(m - k[1]), k))  # h with small indices first
        return sum((h(n - k, m - l) * self._s[k, l] for k, l in near), Expr({}, {}, self.omitted))

    # ---- display
    def __repr__(self):
        return "SignalModel({" + ", ".join(f"{k}: {self._s[k]!r}" for k in sorted(self._s)) + "})"

    def latex(self) -> str:
        from .render import signal_latex

        return signal_latex(self)

    def _repr_latex_(self):
        return f"$\\displaystyle {self.latex()}$"


def _signal(x):
    if isinstance(x, SignalModel):
        return x
    x = as_expr(x)
    return x if x is NotImplemented else SignalModel._of({(0, 0): x})


def _function_of_phi(x, what) -> SignalModel:
    """Turn x into a real function of φ alone. `what` is its name in error messages."""
    out = _signal(x)
    if out is NotImplemented:
        raise TypeError(f"{what} must be a number, a coefficient or a formula in phi (got {x!r})")
    if any(key != ((), None, ONE) for s in out._s.values() for key in s.terms):
        raise ValueError(f"{what} can only contain phi and coefficients that do not depend on ell")
    if any(n for n, _ in out._s):
        raise ValueError(f"{what} cannot depend on the detector orientation psi")
    if out != out.conj():
        raise ValueError(f"{what} must be real (is a real=True missing on a coefficient?)")
    return out
