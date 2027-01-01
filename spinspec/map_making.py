"""Map-making: solve the matrix of h_{n,m} to get T̂ and P̂ from the signal d (same definition as map_make in SBM 0.5).

Detector i has the signal d_i = Σ S̃_{n'} e^{-in'ψ_i} and N_i hits (n stands for a pair (n, m)). The least-squares solution is

    Ŝ_n = Σ_k [H^{-1}]_{n,k} Σ_i (N_i/N) Σ_{n'} h^{(i)}_{k-n'} S̃^{(i)}_{n'},    H_{k,k'} = Σ_i (N_i/N) h^{(i)}_{k-k'}

with T̂ = Ŝ_{0,0} and P̂ = 2 Ŝ_{2,0}. Everything that multiplies S̃ is collected into one scan field K:

    Ŝ_n = Σ_i Σ_{n'} K^{(i)}_{n,n'} S̃^{(i)}_{n'},    K^{(i)}_{n,n'} = Σ_k [H^{-1}]_{n,k} (N_i/N) h^{(i)}_{k-n'}

K is deterministic and has spin n - n'. So P̂ has the same normal form as any other expression, and C_ℓ follows directly.
For a solved component n', Σ_i K^{(i)}_{n,n'} = δ_{n,n'}.

For a fast HWP (`Orientation("h", fast_hwp=True)`), h = 0 for m ≠ 0 and H splits into one block per m. K between components
of different m is 0, and K = h_{n-n',0} if only one component has that m.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import permutations

import numpy as np
import sympy as sp

from .algebra import ONE, Expr, Factor, Orientation, Scan, ScanAtom, _integer, _merge, as_expr, phase
from .signal_model import SignalModel

ZERO = (0, 0)


def _minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def _opposite(a):
    return -a[0], -a[1]


# ---------------------------------------------------------------- solved components


@dataclass(frozen=True)
class Basis:
    """The components (n, m) to solve for. The conjugate (-n, -m) of each, except (0, 0), is included automatically.

    Basis.iqu()                       T, Q, U (3×3)
    Basis.qu()                        Q, U only (2×2). Whether to difference detectors is set by `difference` of map_make
    Basis.iqu().extend([(1, 0)])      solve for other components too
    With an HWP, use Basis.iqu(hwp=True); polarization is then (2, 4).
    """

    couples: tuple[tuple[int, int], ...]
    polarization: tuple[int, int] | None = None

    def __post_init__(self):
        couples = tuple((_integer(n, "n"), _integer(m, "m")) for n, m in self.couples)
        object.__setattr__(self, "couples", couples)
        if not couples:
            raise ValueError("there are no components to solve for")
        if len(set(self.full)) != len(self.full):
            raise ValueError(f"a component or its conjugate appears twice: {couples}")
        if self.polarization is not None and self.polarization not in couples:
            raise ValueError(f"the polarization component {self.polarization} is not among the solved components")

    @classmethod
    def iqu(cls, hwp=False) -> "Basis":
        pol = (2, 4) if hwp else (2, 0)
        return cls((ZERO, pol), pol)

    @classmethod
    def qu(cls, hwp=False) -> "Basis":
        pol = (2, 4) if hwp else (2, 0)
        return cls((pol,), pol)

    def extend(self, couples) -> "Basis":
        return Basis((*self.couples, *couples), self.polarization)

    @property
    def full(self) -> tuple[tuple[int, int], ...]:
        """The rows and columns of the matrix. Each component is followed by its conjugate."""
        return tuple(k for c in self.couples for k in ((c,) if c == ZERO else (c, _opposite(c))))


# ---------------------------------------------------------------- the matrix


@dataclass(frozen=True)
class Detector:
    """One scan orientation. `angle` is the rotation from the shared h (a SymPy expression)."""

    h: str
    latex: str
    det: object
    angle: sp.Expr
    fast_hwp: bool = False


@dataclass(frozen=True)
class System:
    """The linear system to solve; this is what defines K."""

    basis: Basis
    detectors: tuple[Detector, ...]

    @property
    def independent(self) -> bool:
        """Do any detectors scan independently (different name or number of h)?"""
        return len({(d.h, d.det) for d in self.detectors}) > 1

    def h(self, i, n) -> Expr:
        """h_n of detector i, measured along its own axis."""
        d = self.detectors[i]
        return Orientation(d.h, d.latex, d.det, d.fast_hwp)(*n) * _scalar(_turn(n[0], d.angle))

    def hits(self, i) -> Expr:
        """N_i/N. Detectors in the same focal plane (same name and number of h) have the same hits."""
        if not self.independent:
            return as_expr(sp.Rational(1, len(self.detectors)))
        d = self.detectors[i]
        if d.det is None:
            return Scan(f"w_{d.h}", 0, real=True, latex=rf"w_{{{d.latex}}}")
        return Scan(f"w_{d.h}[{d.det}]", 0, real=True, latex=f"w^{{({d.det})}}")

    def matrix(self, k, l, short=False) -> Expr:
        """H_{k,l} = h_{k-l}, averaged over detectors. With `short`, that average is written h^{(tot)}."""
        if k == l:
            return as_expr(1)
        x = sum((self.hits(i) * self.h(i, _minus(k, l)) for i in range(len(self.detectors))), as_expr(0))
        if short and self.independent and x.terms:
            return Orientation("h", self.detectors[0].latex, r"\mathrm{tot}")(*_minus(k, l))
        return x

    def block(self, n) -> tuple[tuple[int, int], ...]:
        """The components coupled to n. If H is block diagonal, the others do not affect the solution for n."""
        found, todo = {n}, [n]
        while todo:
            k = todo.pop()
            new = [l for l in self.basis.full if l not in found and self.matrix(k, l).terms]
            found.update(new)
            todo += new
        return tuple(k for k in self.basis.full if k in found)


def _scalar(c) -> Expr:
    return Expr({((), None, ONE): c})


def _turn(k, angle):
    """e^{ik angle}"""
    return sp.expand(sp.exp(sp.I * k * angle))


def _divisible(x: Expr) -> bool:
    """Is this coefficient known to be nonzero (a number, or a single term)?"""
    c = x.terms.get(((), None, ONE), sp.Integer(0))
    return c != 0 and (not c.free_symbols or not sp.expand(c).is_Add)


@dataclass(frozen=True)
class Kernel:
    """The definition of K^{(i)}_{n,k}."""

    system: System
    i: int
    n: tuple[int, int]
    k: tuple[int, int]

    def fraction(self, short=False) -> tuple[Expr, Expr]:
        """(numerator, denominator): K = (N_i/N) × numerator / denominator. The denominator is the determinant of H restricted
        to the components coupled to n."""
        s, block = self.system, self.system.block(self.n)
        H = [[s.matrix(a, b, short) for b in block] for a in block]
        row, size = block.index(self.n), len(block)
        top = as_expr(0)
        for a, k in enumerate(block):  # [H^{-1}]_{n,k} = (-1)^{n+k} det(H without row k and column n) / det H
            minor = [[H[r][c] for c in range(size) if c != row] for r in range(size) if r != a]
            sign = -1 if (row + a) % 2 else 1
            top = top + sign * _det(minor) * s.h(self.i, _minus(k, self.k))
        return top, _det(H)


def _det(rows) -> Expr:
    total = as_expr(0)
    for p in permutations(range(len(rows))):
        sign = sum(p[a] > p[b] for a in range(len(p)) for b in range(a + 1, len(p)))
        term = as_expr(-1 if sign % 2 else 1)
        for r, c in enumerate(p):
            term = term * rows[r][c]
            if not term.terms:
                break
        else:
            total = total + term
    return total


# ---------------------------------------------------------------- making maps


def map_make(data, basis, name="K", *, difference=False) -> "MapMakingResult":
    """T̂ and P̂ from solving the matrix of h. `data` is (h, d), or one pair per detector: [(h_1, d_1), (h_2, d_2), …].

    h is an `Orientation`, and d the signal written with the detector's own ψ (along its polarization axis). In the same
    focal plane, a detector rotated by 90° is (h.rotate(pi/2), d_2). One that scans independently has Orientation("h", det=2).
    For the cross-spectrum of two maps, give their K different names with `name`.

    difference=True solves for the difference (d_1 - d_2)/2 of an orthogonal pair [(h, d_1), (h.rotate(pi/2), d_2)].
    T cancels in the difference, so normally use Basis.qu(). With Basis.iqu(), T̂ is the leakage of T.
    """
    data = [data] if isinstance(data, tuple) else list(data)
    if not data:
        raise ValueError("there are no detectors")
    for x in data:
        if not (isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], Orientation) and isinstance(x[1], SignalModel)):
            raise TypeError("data must be a pair (Orientation, signal d) or a list of them: map_make((h, d), Basis.iqu())")
        x[1].check()
    if not isinstance(basis, Basis):
        raise TypeError("give the components to solve for as a Basis, such as Basis.iqu()")
    if difference:
        data = [_difference(data)]
    symbols, detectors = as_expr(0), []
    for h, _ in data:
        phase(1, h.angle)  # checks that the angle is real
        symbols = Expr({}, _merge(symbols, h.angle))
        angle = h.angle.terms.get(((), None, ONE), sp.Integer(0))
        detectors.append(Detector(h.name, h.latex, h.det, angle, h.fast_hwp))
    if len({d.fast_hwp for d in detectors}) > 1:
        raise ValueError("fast_hwp must be the same for all detectors")
    scans = {(d.h, d.det) for d in detectors}
    if len({det for _, det in scans}) < len(scans):
        raise ValueError('number the separate scans: Orientation("h", det=1), Orientation("h", det=2)')
    system, signals = System(basis, tuple(detectors)), tuple(d for _, d in data)
    if not difference and _intensity_left(system, signals):
        warnings.warn("this Basis does not solve for T, and T does not cancel between the detectors, so it leaks into P̂. "
                      "For the difference of an orthogonal pair, use difference=True; to solve for T, use Basis.iqu()",
                      stacklevel=2)
    return MapMakingResult(system, signals, symbols.symbols, name)


def _difference(data):
    """The difference of an orthogonal pair. The second signal is first rewritten along the polarization axis of the first."""
    example = "[(h, d1), (h.rotate(pi/2), d2)]"
    if len(data) != 2:
        raise ValueError(f"difference=True takes the difference of two detectors (got {len(data)}): {example}")
    (h1, d1), (h2, d2) = data
    if (h1.name, h1.det, h1.fast_hwp) != (h2.name, h2.det, h2.fast_hwp):
        raise ValueError(f"only two detectors that scan with the same h can be differenced: {example}")
    turn = h1.angle - h2.angle
    if phase(2, turn) != -1:
        raise ValueError(f"only two detectors oriented 90° apart can be differenced: {example}. Write each d along the "
                         "polarization axis of its own detector, and write 90° as pi/2 with the pi of spinspec")
    return h1, (d1 - d2.rotate(turn)) / 2


def _intensity_left(system, signals) -> bool:
    """When T is not solved for, does it fail to cancel between the detectors and enter P̂?

    The T in P̂ comes from b_k = Σ_i (N_i/N) h^{(i)}_k S̃^{(i)}_{0,0}, for the components k coupled to polarization.
    It is measured with every coefficient set to 0.01, relative to one ideal detector. Leakage caused by errors, such as
    a gain mismatch of a few percent in an orthogonal pair, does not count.
    """
    basis = system.basis
    if ZERO in basis.full or basis.polarization is None:
        return False

    def largest(x):  # the largest coefficient of any sky field
        total = {}
        for (scan, sky, filt), c in x.terms.items():
            if sky is not None and not sky.eth:
                value = c * filt
                value = complex(value.subs({s: 0.01 for s in value.free_symbols}))
                total[scan, sky] = total.get((scan, sky), 0) + value
        return max(map(abs, total.values()), default=0)

    polarization = max(largest(d.component(*basis.polarization)) for d in signals) or 0.5
    leak = max(largest(sum((system.hits(i) * system.h(i, k) * d.component(0) for i, d in enumerate(signals)), as_expr(0)))
               for k in system.block(basis.polarization))
    return leak > 0.1 * 2 * polarization


@dataclass(frozen=True)
class KernelInputs:
    """What `kernels` needs. h maps the name of each map to its (n, m).

    hits lists the detectors whose hit counts are required. Even if it is empty, pass hits if some pixels are unobserved.
    """

    h: dict[str, tuple[int, int]]
    hits: tuple[object, ...]
    coeffs: tuple[str, ...]

    def check(self, h, hits, coeffs):
        missing = []
        if names := sorted(self.h.keys() - h.keys()):
            missing.append(f"scan fields {names}")
        if self.hits and hits is not None and not isinstance(hits, dict):
            raise TypeError("give the hits per detector as {det: array}")
        if self.hits and (dets := [i for i in self.hits if hits is None or i not in hits]):
            missing.append(f"hits of the detectors {dets}")
        if names := sorted(set(self.coeffs) - coeffs.keys()):
            missing.append(f"coefficients {names}")
        if missing:
            raise KeyError("missing: " + "; ".join(missing))


@dataclass
class _KernelEquations:
    """H K = right-hand side. Also records the fields left as h because no matrix has to be solved."""

    matrix: list[list[Expr]]
    rhs: list[list[Expr]]
    kernels: list[ScanAtom]
    plain: list[ScanAtom]

    def inputs(self, system: System) -> KernelInputs:
        # w is made from the hits, so it is not requested as an h map.
        weights, hits = set(), ()
        if system.independent and (self.kernels or self.plain):
            hits = tuple(dict.fromkeys(d.det for d in system.detectors))
            weights = {system.hits(i).name for i in range(len(system.detectors))}

        fields = set(self.plain)
        coeffs = set()
        for row in (*self.matrix, *self.rhs):
            for expr in row:
                for (scan, _, _), c in expr.terms.items():
                    fields.update(f.atom for f in scan)
                    coeffs.update(s.name for s in c.free_symbols)
        h = {a.name: (a.spin, a.m) for a in fields if a.name not in weights}
        return KernelInputs(dict(sorted(h.items())), hits, tuple(sorted(coeffs)))


class MapMakingResult:
    """The result of `map_make`. T̂ is `.T`, P̂ is `.P`, and other solved components are `.component(n, m)`."""

    def __init__(self, system, signals, symbols, name="K"):
        self.system, self.signals, self.basis, self.name = system, signals, system.basis, name
        self._symbols, self._rows = symbols, {}
        # The detector number on K: the det of h if that tells the detectors apart, otherwise the position in `data`
        dets, count = [d.det for d in system.detectors], len(system.detectors)
        self._labels = dets if None not in dets and len(set(dets)) == count else list(range(1, count + 1))
        if count == 1:
            self._labels = [None]

    @property
    def T(self) -> Expr:
        return self.component(0, 0)

    @property
    def P(self) -> Expr:
        if self.basis.polarization is None:
            raise ValueError("this Basis has no polarization; use component(n, m)")
        return self.component(*self.basis.polarization)

    def component(self, n, m=0) -> Expr:
        """A solved component: the coefficient Ẑ in d = T̂ + Σ Re(Ẑ_{n,m} e^{-i(nψ+mφ)}), which is 2 Ŝ_{n,m} except for (0, 0)."""
        n = (n, m)
        if n not in self.basis.full:
            raise ValueError(f"component {n} was not solved for (solved components: {self.basis.couples})")
        if n not in self._rows:
            self._rows[n] = self._solve(n) * (1 if n == ZERO else 2)
        return self._rows[n]

    def _solve(self, n) -> Expr:
        """Ŝ_n = Σ K^{(i)}_{n,n'} S̃^{(i)}_{n'}, with the number of K reduced by the relations between detectors."""
        same = self._representatives(n)
        out = Expr({}, self._symbols)
        for k in sorted({k for d in self.signals for k in d._s}, key=lambda k: (k != n, abs(k[0]), abs(k[1]), k)):
            sky, total = {}, {}
            for i, d in enumerate(self.signals):
                r, turn = same[i]
                turn = _scalar(turn(k))
                sky[r] = sky.get(r, as_expr(0)) + turn * d.component(*k)
                total[r] = total.get(r, as_expr(0)) + turn
            kernels = {r: self._kernel(r, n, k) for r in sky}
            if k in self.basis.full:  # Σ_r total_r K_r = δ eliminates one K
                last = next((r for r in reversed(kernels) if _divisible(total[r])), None)
                if last is not None:
                    rest = sum((total[r] * kernels[r] for r in kernels if r != last), as_expr(0))
                    kernels[last] = (as_expr(int(k == n)) - rest) / total[last]
            for r, kernel in kernels.items():
                out = out + kernel * sky[r]
        return out

    def _representatives(self, n):
        """[(r, turn)], where r is the first detector such that K^{(i)}_{n,k} = turn(k) K^{(r)}_{n,k}.

        For detectors sharing a rotated h, the K are proportional if e^{ik(a_i-a_r)} is equal for all k coupled to n.
        """
        detectors, block = self.system.detectors, self.system.block(n)
        out = []
        for i, d in enumerate(detectors):
            for r in dict.fromkeys(x[0] for x in out):
                e, diff = detectors[r], sp.expand(d.angle - detectors[r].angle)
                if (d.h, d.det) == (e.h, e.det) and len({_turn(k[0], diff) for k in block}) == 1:
                    out.append((r, lambda k, diff=diff: _turn(n[0] - k[0], diff)))
                    break
            else:
                out.append((i, lambda k: ONE))
        return out

    def _kernel(self, i, n, k) -> Expr:
        if (n, k) < (_opposite(n), _opposite(k)):
            return self._kernel(i, _opposite(n), _opposite(k)).conj()
        s = self.system
        if s.detectors[i].fast_hwp:
            block = s.block(n)
            if not any(s.h(i, _minus(b, k)).terms for b in block):  # different m, not coupled
                return as_expr(0)
            if len(block) == 1 and not s.independent:               # no matrix needed, so keep h itself
                return s.hits(i) * s.h(i, _minus(n, k))
        det = self._labels[i]
        plain = not any(m for _, m in (*self.basis.full, k))
        label = lambda n, k: (f"{n[0]},{k[0]}" if plain else f"({n[0]},{n[1]}),({k[0]},{k[1]})")
        show = lambda n, k: self.name + (f"^{{({det})}}" if det else "") + f"_{{{label(n, k)}}}"
        name = self.name + (f"[{det}]" if det else "") + f"({n[0]},{n[1]};{k[0]},{k[1]})"
        atom = ScanAtom(name, n[0] - k[0], n == k == ZERO, show(n, k), show(_opposite(n), _opposite(k)),
                        n[1] - k[1], Kernel(s, i, n, k))
        return Expr({((Factor(atom),), None, ONE): ONE})

    # ---- definition and values of K
    def _used(self) -> list[ScanAtom]:
        """The scan fields in the solved components: K, and any h that was kept as it is (it has no rule)."""
        atoms = {f.atom: None for c in self.basis.couples for scan, *_ in self.component(*c).terms for f in scan}
        return list(atoms)

    def definitions(self, *exprs) -> list[str]:
        """LaTeX of the definitions of K. Given expressions, only the K that appear in them.

        For matrices up to 3×3 they are formulas in h; larger ones keep the inverse matrix.
        """
        from .render import expr_latex

        def write(x):  # terms with few h first
            terms = dict(sorted(x.terms.items(), key=lambda kv: len(kv[0][0])))
            return expr_latex(Expr(terms, {**x.symbols, **self._symbols}))

        atoms = {f.atom for x in exprs for scan, *_ in x.terms for f in scan}
        s, matrix, bottoms, rows = self.system, False, [], []
        for atom in self._used():
            rule = atom.rule
            if rule is None or exprs and atom not in atoms:
                continue
            if len(s.block(rule.n)) > 3:
                rows.append((atom.latex, self._row_latex(rule, write), None))
                matrix = True
                continue
            top, bottom = rule.fraction(short=True)
            top = write(top) if len(top.terms) == 1 or bottom != 1 else rf"\left( {write(top)} \right)"
            weight = s.hits(rule.i)
            if top == "1" and weight != 1:
                top, weight = write(weight), 1
            text = write(bottom)
            if len(bottom.terms) > 3 and text not in bottoms:  # a long denominator is called D and shown separately
                bottoms.append(text)
            rows.append((atom.latex, "" if weight == 1 else write(weight) + r"\, ", (top, text)))
        letter = lambda text: "D" if len(bottoms) == 1 else f"D_{{{bottoms.index(text) + 1}}}"
        out = [f"{letter(text)} = {text}" for text in bottoms]
        for left, front, parts in rows:
            if parts:
                top, text = parts
                text = letter(text) if text in bottoms else text
                front += top if text == "1" else rf"\frac{{{top}}}{{{text}}}"
            out.append(f"{left} = {front}")
        if matrix:
            full = self.basis.full
            rows = r" \\ ".join(" & ".join(write(s.matrix(k, l, short=True)) for l in full) for k in full)
            order = ",\\, ".join(str(k) for k in full)
            out.insert(0, rf"H = \begin{{pmatrix}} {rows} \end{{pmatrix}} \qquad (n, m) = {order}")
        if s.independent and out:
            general = lambda h, det: Orientation(h, s.detectors[0].latex, det)(1, 0).latex().replace("{1,0}", "{n,m}")
            total = []
            for i, d in enumerate(s.detectors):
                turn = "" if d.angle == 0 else rf"e^{{i n \left({write(_scalar(d.angle))}\right)}}\, "
                total.append(rf"{write(s.hits(i))}\, {turn}{general(d.h, d.det)}")
            out.insert(0, general("h", r"\mathrm{tot}") + " = " + " + ".join(total))
        return out

    def _row_latex(self, rule, write):
        s, full = self.system, self.basis.full
        column = r" \\ ".join(write(s.hits(rule.i) * s.h(rule.i, _minus(k, rule.k))) for k in full)
        return rf"\left[ H^{{-1}} \begin{{pmatrix}} {column} \end{{pmatrix}} \right]_{{{rule.n[0]},{rule.n[1]}}}"

    def _kernel_equations(self) -> _KernelEquations:
        """The linear system, shared by the list of inputs and the numerical solution."""
        atoms = self._used()
        if not atoms:
            return _KernelEquations([], [], [], [])
        s, full = self.system, self.basis.full
        kernels = [a for a in atoms if a.rule]
        plain = [a for a in atoms if not a.rule]
        matrix = [[s.matrix(k, l) for l in full] for k in full]
        rhs = [[s.hits(a.rule.i) * s.h(a.rule.i, _minus(k, a.rule.k)) for a in kernels] for k in full]
        return _KernelEquations(matrix, rhs, kernels, plain)

    def kernel_inputs(self) -> KernelInputs:
        """What `kernels` needs: the scan fields h, the detectors whose hits are required, and the rotation coefficients.

        Example: {name: H.h(n, m) for name, (n, m) in result.kernel_inputs().h.items()}
        Even if `hits` is empty, pass the hits for a scan with unobserved pixels.
        """
        return self._kernel_equations().inputs(self.system)

    def kernels(self, h, hits=None, coeffs=None) -> dict[str, np.ndarray]:
        """The value of each K in every pixel, as {name of K: array}. Includes any h that was kept as it is.

        h       {"h(2,0)": array, …}, the averages ⟨e^{i(nψ+mφ)}⟩ per pixel. `h(2).name` gives the name
        hits    An array of hits, or {detector number det: array} (required) if detectors scan independently.
                Pass it even for one detector if the maps have h = 0 in pixels without hits (as from SBM).
                h = 0 alone looks like a perfectly uniform pixel. Without hits, a warning is given if only some pixels have h = 0
        coeffs  {"g": value}. Needed if the angle of `h.rotate(angle)` contains coefficients

        Pixels where the matrix cannot be solved (no hits, or an eigenvalue ratio of 1e-12 or less) are NaN.
        """
        equations = self._kernel_equations()
        if not equations.matrix:
            return {}
        coeffs = coeffs or {}
        needed = equations.inputs(self.system)
        needed.check(h, hits, coeffs)
        fields = {k: np.asarray(h[k]) for k in needed.h}
        if hits is None and (count := _suspect_pixels(fields)):
            warnings.warn(f"hits were not given, and every h in use is exactly 0 in {count} pixels. These are now treated as "
                          "pixels without leakage. If they are unobserved pixels, use kernels(h, hits=hit_counts)",
                          stacklevel=2)
        fields, seen = _scan_fields(self.system, fields, hits)

        def values(rows):
            return [[scan_value(x, fields, coeffs) for x in row] for row in rows]

        plain = {a.name: fields[a.name] for a in equations.plain}
        solved, ok = _solve_pixels(values(equations.matrix), values(equations.rhs), seen, plain)
        full = self.basis.full
        out = {a.name: solved[..., full.index(a.rule.n), j] for j, a in enumerate(equations.kernels)}
        return out | {name: np.where(ok & np.isfinite(x), x, np.nan) for name, x in plain.items()}


def _suspect_pixels(fields):
    """The number of pixels where every h is exactly 0. If that is all of them, a scan with h = 0 is assumed: returns 0."""
    empty = np.bool_(bool(fields))
    for x in fields.values():
        empty = empty & (x == 0)
    count = np.count_nonzero(empty)
    return 0 if count == np.size(empty) else count


def _scan_fields(system, fields, hits):
    """Drop the h of detectors without hits, and add the weights N_i/N of the detectors."""
    if hits is None:
        return fields, True
    if not isinstance(hits, dict):
        hits = {system.detectors[0].det: hits}
    if missing := {d.det for d in system.detectors} - hits.keys():
        raise KeyError(f"missing: hits of the detectors {sorted(missing, key=str)}")
    counts = [np.asarray(hits[d.det], float) for d in system.detectors]
    total = sum(counts)
    seen = total > 0
    # Detectors sharing a rotated h each count in the total hits, but their map is processed only once.
    processed = set()
    for i, (d, n) in enumerate(zip(system.detectors, counts)):
        if d.det in processed:
            continue
        processed.add(d.det)
        prefix = (d.h if d.det is None else f"{d.h}[{d.det}]") + "("
        for name in fields:
            if name.startswith(prefix):
                fields[name] = np.where(n > 0, fields[name], 0)
        if system.independent:
            fields[system.hits(i).name] = n / np.where(seen, total, 1)
    return fields, seen


def _solve_pixels(matrix, rhs, seen, plain):
    """Solve H K = right-hand side in every pixel. Unobserved, non-finite and ill-conditioned pixels become NaN."""
    shape = np.broadcast_shapes(np.shape(seen), *(np.shape(x) for row in (*matrix, *rhs, plain.values()) for x in row))

    def stack(rows):
        if not rows[0]:
            return np.empty((*shape, len(rows), 0), complex)
        a = np.array([[np.broadcast_to(x, shape) for x in row] for row in rows], complex)
        return np.moveaxis(a, (0, 1), (-2, -1))

    H, right = stack(matrix), stack(rhs)
    ok = np.isfinite(H).all((-2, -1)) & np.isfinite(right).all((-2, -1)) & seen
    eigen = np.linalg.eigvalsh(np.where(ok[..., None, None], H, np.eye(len(matrix))))
    ok &= eigen[..., 0] > 1e-12 * eigen[..., -1]
    solved = np.full(right.shape, np.nan, complex)
    solved[ok] = np.linalg.solve(H[ok], right[ok])
    return solved, ok


def scan_value(x, fields, coeffs):
    """Value of an expression of scan fields only. With sky fields, use x.evaluate_pixel."""
    return x.evaluate_pixel(coeffs=coeffs, fields=fields)
