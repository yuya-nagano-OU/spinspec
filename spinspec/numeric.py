"""Numerical evaluation of the derived formulas.

Scan fields are given as HEALPix maps (`evaluate_maps`) or as coefficients h_lm (`evaluate`; for checks at low ℓ).
Coefficients go into a[l, L+m] of an array a of shape (L+1, 2L+1).

The sums over ℓ1 and ℓ2 use products of correlation functions, which give the same value without 3j symbols (`CouplingSum`).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import factorial, pi, sqrt

import numpy as np
import sympy as sp

from .algebra import LL, Expr, Factor
from .pixel import kernel_hint, scan_product


@lru_cache(maxsize=None)
def wigner3j(l1, l2, l3, m1, m2, m3) -> float:
    """Wigner 3j symbol (Racah's formula, summed in integers)."""
    if m1 + m2 + m3 or abs(m1) > l1 or abs(m2) > l2 or abs(m3) > l3 or not abs(l1 - l2) <= l3 <= l1 + l2:
        return 0.0
    f = factorial
    lo = max(0, l2 - l3 - m1, l1 - l3 + m2)
    hi = min(l1 + l2 - l3, l1 - m1, l2 + m2)
    total = sp.Integer(0)
    for k in range(lo, hi + 1):
        d = (f(k) * f(l3 - l2 + k + m1) * f(l3 - l1 + k - m2)
             * f(l1 + l2 - l3 - k) * f(l1 - k - m1) * f(l2 - k + m2))
        total += sp.Rational((-1) ** k, d)
    norm = sp.Rational(f(l1 + l2 - l3) * f(l1 - l2 + l3) * f(-l1 + l2 + l3), f(l1 + l2 + l3 + 1))
    for l, m in ((l1, m1), (l2, m2), (l3, m3)):
        norm *= f(l + m) * f(l - m)
    return (-1) ** (l1 - l2 - m3) * float(total * sp.sqrt(norm))


# ---------------------------------------------------------------- spherical harmonics


def sYlm(s, l, m, theta, phi):
    """Spin-s spherical harmonics (Goldberg's formula, Condon-Shortley phase)."""
    if l < max(abs(s), abs(m)):
        return np.zeros(np.broadcast(theta, phi).shape, complex)
    f, c, d = factorial, np.cos(theta / 2), np.sin(theta / 2)
    norm = (-1) ** m * sqrt(f(l + m) * f(l - m) * (2 * l + 1) / (4 * pi * f(l + s) * f(l - s)))
    total = 0
    for r in range(max(0, m - s), min(l - s, l + m) + 1):
        binom = f(l - s) // (f(r) * f(l - s - r)) * (f(l + s) // (f(r + s - m) * f(l + m - r)))
        total = total + (-1) ** (l - r - s) * binom * c ** (2 * r + s - m) * d ** (2 * l - 2 * r - s + m)
    return norm * total * np.exp(1j * m * phi)


class Grid:
    """A grid on the sphere that integrates exactly any polynomial whose ℓ add up to at most `band`."""

    def __init__(self, band):
        x, w = np.polynomial.legendre.leggauss(band // 2 + 1)
        n = band + 1
        self.theta, self.phi = np.meshgrid(np.arccos(x), 2 * pi * np.arange(n) / n, indexing="ij")
        self.weight = np.repeat(w[:, None], n, axis=1) * 2 * pi / n

    def synthesize(self, alm, spin):
        L = len(alm) - 1
        return sum((alm[l, L + m] * sYlm(spin, l, m, self.theta, self.phi)
                    for l in range(abs(spin), L + 1) for m in range(-l, l + 1)),
                   np.zeros(self.theta.shape, complex))  # a field of 0 if L < |spin|

    def analyze(self, field, spin, L):
        alm = np.zeros((L + 1, 2 * L + 1), complex)
        for l in range(abs(spin), L + 1):
            for m in range(-l, l + 1):
                alm[l, L + m] = (self.weight * field * sYlm(spin, l, m, self.theta, self.phi).conj()).sum()
        return alm


def conjugate_alm(alm, spin):
    """The coefficients of a complex-conjugated field: (f*)_lm = (-1)^{s+m} f*_{l,-m}"""
    L = len(alm) - 1
    signs = (-1.0) ** (spin + np.arange(-L, L + 1))
    return signs * alm[:, ::-1].conj()


def cross_spectrum(a, b):
    L = min(len(a), len(b)) - 1
    La, Lb = len(a) - 1, len(b) - 1
    return np.array([(a[l, La - l:La + l + 1] * b[l, Lb - l:Lb + l + 1].conj()).sum() / (2 * l + 1)
                     for l in range(L + 1)])


# ---------------------------------------------------------------- sums over ℓ1 and ℓ2


def _wigner_d(a, b, x, lmax):
    """Yield (ℓ, array) of the Wigner small d-matrix d^ℓ_{a,b}(x = cosβ) for ℓ from max(|a|, |b|) to lmax."""
    low = max(abs(a), abs(b))
    c, s, f = np.sqrt((1 + x) / 2), np.sqrt((1 - x) / 2), factorial
    now, last = np.zeros_like(x), np.zeros_like(x)
    for k in range(max(0, b - a), min(low + b, low - a) + 1):
        now += ((-1) ** (k + a - b) / (f(low + b - k) * f(k) * f(a - b + k) * f(low - a - k))
                * c ** (2 * low + b - a - 2 * k) * s ** (a - b + 2 * k))
    now *= sqrt(f(low + a) * f(low - a) * f(low + b) * f(low - b))
    for l in range(low, lmax + 1):
        yield l, now
        if l == 0:
            now, last = x * now, now
            continue
        root = sqrt(((l + 1) ** 2 - a * a) * ((l + 1) ** 2 - b * b))
        new = ((2 * l + 1) * (l * (l + 1) * x - a * b) * now
               - (l + 1) * sqrt((l * l - a * a) * (l * l - b * b)) * last) / (l * root)
        now, last = new, now


@lru_cache(maxsize=4)
def _gauss_legendre(n):
    """Gauss-Legendre nodes and weights. Fast for thousands of nodes (NumPy's leggauss takes n^3 time)."""
    x = np.cos(pi * (np.arange(n) + 0.75) / (n + 0.5))
    for _ in range(5):
        now, last = x, np.ones(n)
        for l in range(1, n):
            now, last = ((2 * l + 1) * x * now - l * last) / (l + 1), now
        slope = n * (last - x * now) / (1 - x * x)
        x = x - now / slope
    return x, 2 / ((1 - x * x) * slope**2)


class CouplingSum:
    """Σ_{ℓ1 ℓ2} (2ℓ1+1)(2ℓ2+1)/4π (ℓ1 ℓ2 ℓ; -s1 -s2 s) (ℓ1 ℓ2 ℓ; -t1 -t2 t) A_ℓ1 B_ℓ2, for ℓ = 0 … lmax.

        ½ ∫ d^{ℓ1}_{s1 t1} d^{ℓ2}_{s2 t2} d^ℓ_{s t} dx = (-1)^{s+t} (product of 3j symbols),    s = s1 + s2,  t = t1 + t2

    turns the sum into the expansion of a product of correlation functions ξ(x) = Σ_ℓ (2ℓ+1)/4π C_ℓ d^ℓ(x). The integrand
    is a polynomial, so the integral is exact.
    l1_max and l2_max are the highest ℓ of the A and B that will be passed.
    """

    def __init__(self, l1_max, l2_max, lmax):
        self.l2_max, self.lmax = l2_max, lmax
        self.x, self.w = _gauss_legendre((l1_max + l2_max + lmax) // 2 + 1)
        self._seen = {}

    def correlation(self, cl, a, b):
        key = (np.asarray(cl).tobytes(), a, b)
        if key not in self._seen:
            self._seen[key] = sum(((2 * l + 1) / (4 * pi) * cl[l] * d for l, d in _wigner_d(a, b, self.x, len(cl) - 1)),
                                  np.zeros_like(self.x))
        return self._seen[key]

    def __call__(self, A, B, scan, sky):
        """scan = (s1, t1), sky = (s2, t2)."""
        s, t = scan[0] + sky[0], scan[1] + sky[1]
        f = 2 * pi * (-1) ** (s + t) * self.w * self.correlation(A, *scan) * self.correlation(B, *sky)
        out = np.zeros(self.lmax + 1, complex)
        for l, d in _wigner_d(s, t, self.x, self.lmax):
            out[l] = f @ d
        return out

    def matrix(self, A, scan, sky):
        """The matrix [ℓ, ℓ2] that multiplies B_ℓ2 (ℓ2 = 0 … l2_max)."""
        s, t = scan[0] + sky[0], scan[1] + sky[1]
        f = 2 * pi * (-1) ** (s + t) * self.w * self.correlation(A, *scan)
        ell = np.arange(self.l2_max + 1)
        return self._rows(s, t, self.lmax) * f @ self._rows(*sky, self.l2_max).T * (2 * ell + 1) / (4 * pi)

    def _rows(self, a, b, lmax):
        """d^ℓ_{a,b}(x) as a matrix with rows ℓ = 0 … lmax."""
        out = np.zeros((lmax + 1, self.x.size))
        for l, d in _wigner_d(a, b, self.x, lmax):
            out[l] = d
        return out


def three_j_sum(A, B, scan, sky, lmax):
    """The same sum as `CouplingSum`, by definition from 3j symbols (for checks; takes time ∝ ℓ^3)."""
    s, t = scan[0] + sky[0], scan[1] + sky[1]
    out = np.zeros(lmax + 1, complex)
    for l in range(max(abs(s), abs(t)), lmax + 1):
        for i, a in enumerate(A):
            for j in range(abs(l - i), min(l + i, len(B) - 1) + 1):
                out[l] += ((2 * i + 1) * (2 * j + 1) / (4 * pi) * a * B[j]
                           * wigner3j(i, j, l, -scan[0], -sky[0], s) * wigner3j(i, j, l, -scan[1], -sky[1], t))
    return out


# ---------------------------------------------------------------- evaluating formulas


def _by_name(d):
    """Turn {symbol or name: value} into {name: value}."""
    out = {}
    for k, v in (d.items() if isinstance(d, dict) else d):
        out[k.name if isinstance(k, Expr) else k] = v
    return out


def evaluate(spectrum, lmax, coeffs, sky, scan, method="fast"):
    """Values of C_ℓ (ℓ = 0 … lmax), with scan fields given as coefficients h_lm.

    coeffs  {"g": 0.1}. For an ℓ-dependent coefficient, an array starting at ℓ = 0
    sky     {"TT": array, "TE": array, …}. An error if a pair in the formula is missing
    scan    {name: h_lm}, where h_lm is an array a[l, L+m]. `h(2).name` gives the name ("h(2,0)")
    method  "3j" sums over ℓ1 and ℓ2 by definition, with 3j symbols (for checks; slow)

    The sums over ℓ1 and ℓ2 run to the length of the arrays. Give the sky C_ℓ in coupled terms equal lengths, beyond lmax.
    spectrum.required_inputs() lists the names that are needed.
    """
    return _evaluate(spectrum, lmax, coeffs, sky, Harmonics(_by_name(scan)), method)


class Harmonics:
    """Spectra of products, and full-sky means, of scan fields given as coefficients h_lm."""

    def __init__(self, scan):
        self.scan, self.cache = scan, {}
        self.names, self.description = scan.keys(), "h_lm"

    def alm(self, factors):
        if factors not in self.cache:
            each = []
            for f in factors:
                if f.atom.name not in self.scan:
                    raise KeyError(f"no h_lm for the scan field {f.atom.name!r}")
                a = np.asarray(self.scan[f.atom.name], complex)
                each.append((conjugate_alm(a, f.atom.spin) if f.conj else a, f.spin))
            alm = each[0][0]
            if len(each) > 1:  # multiply on the sphere and expand again
                L = sum(len(a) - 1 for a, _ in each)
                grid = Grid(2 * L)
                field = np.prod([grid.synthesize(a, s) for a, s in each], axis=0)
                alm = grid.analyze(field, sum(s for _, s in each), L)
            self.cache[factors] = alm
        return self.cache[factors]

    def cl(self, a, b):
        return cross_spectrum(self.alm(a), self.alm(b))

    def mean(self, factors):
        alm = self.alm(factors)
        return alm[0, len(alm) - 1] / sqrt(4 * pi)


def evaluate_maps(spectrum, lmax, coeffs, sky, maps, lmax_scan=None, iterations=3):
    """Values of C_ℓ (ℓ = 0 … lmax), with scan fields given as HEALPix maps (RING). Needs healpy.

    coeffs, sky   As in `evaluate`. Give `sky` beyond the ℓ you will use (the ℓ2 sum runs to the length given)
    maps          {name: map}, for example `{"W": w, **m.kernels(h, hits)}`. Extra maps are allowed
    lmax_scan     The highest ℓ1 in the expansion of the scan fields. Default: 3 nside - 1
    iterations    Number of iterations that reduce the expansion error (`iter` in healpy)

    Where the mask is 0, K and other fields need no value (they may be NaN).
    """
    return _evaluate(spectrum, lmax, coeffs, sky, Maps(_by_name(maps), lmax_scan, iterations), "fast")


class Maps:
    """Spectra of products, and full-sky means, of scan fields given as maps."""

    def __init__(self, maps, lmax_scan=None, iterations=3):
        self.maps, self.lmax, self.iterations, self.cache = maps, lmax_scan, iterations, {}
        self.names, self.description = maps.keys(), "maps"

    def product(self, factors):
        missing = {f.atom.name for f in factors} - set(self.maps)
        if missing:
            raise KeyError(f"no maps for the scan fields {sorted(missing)}")
        x = np.asarray(scan_product(factors, self.maps))
        bad = np.count_nonzero(~np.isfinite(x))
        if bad:
            name = "·".join(f.atom.name for f in factors)
            raise ValueError(f"{name} has no value in {bad} pixels. Multiply the maps by a Mask that is 0 there: "
                             "eb_spectra(W * m.P, W * m.T)")
        return x

    def alm(self, factors):
        """(e, b, p, q): the coefficients are p e_ℓm + q b_ℓm, where e and b obey the conjugation rule of a real field (as in
        healpy).

        For negative spin, they come from the complex conjugate field: (f*)_ℓm = (-1)^s (p* e + q* b)_ℓm.
        """
        spin = sum(f.spin for f in factors)
        if factors not in self.cache:
            other = tuple(sorted((f.conjugate() for f in factors), key=Factor.sort_key))
            if spin < 0 or other in self.cache:
                e, b, p, q = self.alm(other)
                self.cache[factors] = e, b, (-1) ** spin * np.conj(p), (-1) ** spin * np.conj(q)
            else:
                e, b = self.analyze(self.product(factors), spin)
                self.cache[factors] = e, b, *((-1, -1j) if spin else (1, 1j))
        return self.cache[factors]

    def analyze(self, x, spin):
        try:
            import healpy as hp
        except ImportError:
            raise ImportError("evaluate_maps needs healpy: pip install healpy") from None
        nside = hp.npix2nside(x.size)
        lmax = 3 * nside - 1 if self.lmax is None else self.lmax
        if spin == 0:
            part = lambda y: hp.map2alm(y, lmax=lmax, iter=self.iterations)
            return part(x.real), part(x.imag) if np.iscomplexobj(x) and x.imag.any() else None
        x = np.array([x.real, x.imag])
        alm = np.array(hp.map2alm_spin(x, spin, lmax=lmax))
        for _ in range(self.iterations):  # map2alm_spin has no iter
            alm += hp.map2alm_spin(x - hp.alm2map_spin(alm, nside, spin, lmax), spin, lmax=lmax)
        return tuple(alm)

    def cl(self, a, b):
        from healpy import alm2cl

        (e, x, p, q), (f, y, r, t) = self.alm(a), self.alm(b)
        pairs = ((e, p), (x, q)), ((f, np.conj(r)), (y, np.conj(t)))
        return sum(c * d * alm2cl(u, v) for u, c in pairs[0] for v, d in pairs[1] if u is not None and v is not None)

    def mean(self, factors):
        """The coefficient at ℓ = 0, improved by iteration, is more accurate than the plain mean over pixels."""
        e, b, p, q = self.alm(factors)
        return (p * e[0] + (0 if b is None else q * b[0])) / sqrt(4 * pi)


def _sky_keys(pair):
    """The keys that may name the same sky C_ℓ. Pairs of component names come first, for foregrounds and the like."""
    return pair, pair[::-1], "".join(pair), "".join(pair[::-1])


def _check_correlations(spectrum, sky):
    """Was a nonzero value given for a correlation taken as 0? Allowed if the pair does not affect this formula."""
    # Correlations taken as zero no longer appear in the simplified formula, so look at the components of the derivation.
    for a, b in combinations(spectrum.components.values(), 2):
        if spectrum.stats.correlated(a, b):
            continue
        pair = (a.name, b.name)
        if any(np.any(sky[k]) for k in _sky_keys(pair) if k in sky) and frozenset(pair) in spectrum.neglected:
            fix = (f"remove {pair!r} from zero in SkyStats" if frozenset(pair) in spectrum.stats.zero
                   else f"use SkyStats(nonzero=[{pair!r}])")
            raise ValueError(f"C^{{{a.name}{b.name}}} is not 0, but the formula was derived without this correlation ({fix})")


def _sky_inputs(spectrum, coeffs, sky, scan):
    """Report everything that is missing at once, and index the sky spectra by pairs of components."""
    needed = spectrum.required_inputs()
    missing, hint = [], ""
    if names := sorted(set(needed.coeffs + needed.ell_coeffs) - coeffs.keys()):
        missing.append(f"coefficients {names}")
    if names := sorted(set(needed.maps) - scan.names):
        missing.append(f"{scan.description} of the scan fields {names}")
        hint = kernel_hint([f for p in spectrum.pieces for f in (*p.a.scan, *p.b.scan)], names)
    out = {}
    for pair in needed.sky:
        key = next((k for k in _sky_keys(pair) if k in sky), None)
        if key is not None:
            out[pair] = np.asarray(sky[key], float)
            if out[pair].ndim != 1 or not out[pair].size:
                raise ValueError(f"the sky spectrum {key!r} must be a one-dimensional array starting at ell = 0")
    if pairs := sorted(set(needed.sky) - out.keys()):
        missing.append(f"sky spectra {pairs}")
    if missing:
        raise KeyError("missing: " + "; ".join(missing) + hint)
    return out


def _check_coupled_lengths(spectrum, sky, lmax):
    """Is any C_ℓ2 in the coupled terms (sums over ℓ2) cut short? `sky` holds only those used in this formula.

    With a short array, the leakage from higher ℓ2 would be lost without an error. So the arrays must reach beyond lmax and
    be as long as the others in the formula. Arrays used only in uncoupled terms need to reach lmax.
    """
    coupled = {pair for p in spectrum.pieces if p.kind == "coupled" for pair in spectrum.content(p)}
    if not coupled:
        return
    shortest = min(len(sky[pair]) for pair in coupled)
    limits = ", ".join(f"{x}{y}: ell = {len(c) - 1}" for (x, y), c in sky.items())
    if shortest <= lmax:
        raise ValueError(f"the sky spectra in coupled terms are needed up to at least ell = {lmax} (got {limits}). "
                         "Power also leaks in from higher ell, so pass them to even higher ell")
    if shortest < max(map(len, sky.values())):
        raise ValueError(f"the sky spectra in coupled terms must have equal lengths (got {limits})")


# max(x, 0). Not sp.Max, which SymPy 1.12 cannot evaluate for arrays
_at_least_0 = sp.Function("_at_least_0", nonnegative=True)


def _evaluate(spectrum, lmax, coeffs, sky, scan, method):
    """Evaluate the formula from cl(a, b), the spectra of products of scan fields, and mean(a), their full-sky means."""
    if method not in ("fast", "3j"):
        raise ValueError(f'method must be "fast" or "3j": {method!r}')
    coeffs, sums = _by_name(coeffs), {}
    _check_correlations(spectrum, sky)
    sky = _sky_inputs(spectrum, coeffs, sky, scan)
    _check_coupled_lengths(spectrum, sky, lmax)

    def number(expr, ells=None):
        """The value of a coefficient. With `ells`, ℓ-dependent coefficients are read at those ℓ."""
        # The factors √((ℓ-j)(ℓ+j+1)) from ð are not used for ℓ < j (there is no such component); take 0 if negative inside
        expr = sp.sympify(expr).replace(
            lambda e: e.is_Pow and e.exp.is_Rational and e.exp.q == 2 and e.has(LL),
            lambda e: _at_least_0(e.base) ** e.exp,
        )
        used = sorted(expr.free_symbols, key=str)
        values = []
        for s in used:
            if s == LL:
                values.append(ells * (ells + 1.0))
                continue
            full, _, dep = spectrum.symbols[s]
            value = coeffs[full]
            if dep:
                value = np.asarray(value)
                if value.ndim != 1 or len(value) < len(ells):
                    raise ValueError(f"the coefficient {full!r} must be a one-dimensional array up to ell = {len(ells) - 1}")
                value = value[ells]
            values.append(value)
        return sp.lambdify(used, expr, [{"_at_least_0": lambda x: np.maximum(x, 0)}, "numpy"])(*values)

    def sky_cl(pair):
        c = sky[pair]
        if len(c) <= lmax:
            raise ValueError(f"the sky spectrum {pair!r} is needed up to ell = {lmax}")
        return c[:lmax + 1]

    def coupled(p, H, S):
        spins = (p.a.scan_spin, p.b.scan_spin), (p.a.sky.spin, p.b.sky.spin)
        if method == "3j":
            return three_j_sum(H, S, *spins, lmax)
        H = H[: lmax + len(S)]  # ℓ1 only goes up to ℓ + ℓ2
        size = len(H) - 1, len(S) - 1
        if size not in sums:
            sums[size] = CouplingSum(*size, lmax)
        return sums[size](H, S, *spins)

    ell = np.arange(lmax + 1)
    out = np.zeros(lmax + 1, complex)
    for pair, c in spectrum.direct.items():
        out += np.where(ell >= spectrum.lmin, number(c, ell) * sky_cl(pair), 0)
    for p in spectrum.pieces:
        value = np.zeros(lmax + 1, complex)
        if p.kind == "fixed":
            if p.a.scan and p.b.scan:
                H = scan.cl(p.a.scan, p.b.scan)
                if len(H) <= lmax:
                    raise ValueError(f"scan field spectra are needed up to ell = {lmax} (got up to ell = {len(H) - 1})")
                value[:] = H[: lmax + 1]
            else:  # if either or both are uniform, only ℓ = 0
                a, b = (scan.mean(x.scan) if x.scan else 1 for x in (p.a, p.b))
                value[0] = 4 * pi * a * np.conj(b)
        else:
            content = {k: complex(c) for k, c in spectrum.content(p).items()}
            if not content:
                continue
            filt = p.a.filt * sp.conjugate(p.b.filt) * p.weight
            if p.kind == "coupled":
                n = len(sky[next(iter(content))])  # _check_coupled_lengths made the lengths equal
                S = sum(c * sky[k] for k, c in content.items()) * number(filt, np.arange(n))
                value = coupled(p, scan.cl(p.a.scan, p.b.scan), S)
            else:
                S = sum(c * sky_cl(k) for k, c in content.items()) * number(filt, ell)
                value[:] = np.where(ell >= max(abs(p.a.spin), abs(p.b.spin)), S, 0)
                if p.kind == "mean":
                    value *= scan.mean(p.a.scan) if p.a.scan else np.conj(scan.mean(p.b.scan))
        value = value * p.sign * complex(number(p.coef))
        out += value.real if p.part == "re" else value.imag if p.part == "im" else value
    return out
