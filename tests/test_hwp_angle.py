"""HWP angle errors that vary with φ (`SignalModel.shift_hwp`).

They are compared with simulated TOD, with the true angle φ + δ(φ) put into the Mueller matrix of the HWP, and with maps from a
least-squares fit of cos and sin of the angle φ of the analysis. This neither expands in δ nor uses signal components, h or K.
The approximation is of first order, so halving δ divides the difference by 4.
"""

from functools import lru_cache

import numpy as np
import pytest
import sympy as sp

from direct import direct_cl
from spinspec import (Basis, Coeff, Mueller, Orientation, Re, SignalModel, Sky, cis, conj, cos, eb_spectra, map_make,
                      phase, phi, pi, psi, sin)
from test_eth import alm, at_points, moved  # noqa: F401  (alm is a fixture)
from test_hwp import CASES, TQU, random_mueller, tod
from test_map_making import analyze
from test_numeric import LMAX

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
a, q, A, eps = (Coeff(x, real=True) for x in ("a", "q", "A", "eps"))
ideal = T + Re(P * cis(-(2 * psi + 4 * phi)))

# errors at 1f, 2f, 4f and 8f, proportional to the amplitude a
delta = a * (0.6 * cos(phi + q) + cos(2 * phi) - 0.5 * sin(4 * phi + 2 * q) + 0.3 * cos(8 * phi - q))
Q = 0.8
SIZES = (0.004, 0.002)


def true_angle(f, size):
    """φ + δ(φ)"""
    return f + size * (0.6 * np.cos(f + Q) + np.cos(2 * f) - 0.5 * np.sin(4 * f + 2 * Q) + 0.3 * np.cos(8 * f - Q))


def check_order(error, effect):
    """`error` is {size of δ: difference from the first-order formula}, `effect` the one without the error (at SIZES[0])."""
    big, small = (np.linalg.norm(error[s]) for s in SIZES)
    assert big / small == pytest.approx(4, rel=0.05)
    assert 1e-9 < big < 0.1 * np.linalg.norm(effect)


@lru_cache(maxsize=None)
def compiled(c):
    names = sorted(c.free_symbols, key=str)
    return [str(x) for x in names], sp.lambdify(names, c, "numpy")


def value(x, coeffs, fields=None):
    """Value of an expression with only T and P (as test_hwp.value; a function, since long coefficients are used many times)."""
    sky, total = {"T": TQU[0], "P": TQU[1] + 1j * TQU[2]}, 0
    for (scan, s, _), c in x.terms.items():
        names, f = compiled(c)
        v = complex(f(*(coeffs[n] for n in names)))
        for y in (*scan, *((s,) if s else ())):
            z = sky[y.atom.name] if y is s else fields[y.atom.name]
            v = v * (np.conj(z) if y.conj else z)
        total = total + v
    return total


# ---------------------------------------------------------------- signals


@pytest.mark.parametrize("frame", ["hwp", "telescope"])
def test_signal_at_the_true_angle(frame, rng):
    """An HWP with all nine elements, and the sky-independent I, Q, U, varying at 1f, 2f and 4f."""
    M, values, matrix = random_mueller(rng, frame)
    x, f = rng.uniform(0, 2 * np.pi, (2, 50))
    d = M.signal(T, P, 0.37).shift_hwp(delta)

    def formula(size):
        known = {**values, "a": size, "q": Q}
        return sum(value(c, known) * np.exp(-1j * (n * x + m * f)) for (n, m), c in d._s.items())

    exact = {s: tod(matrix, x, true_angle(f, s), 0.37, frame) for s in SIZES}
    np.testing.assert_allclose(formula(0), tod(matrix, x, f, 0.37, frame), atol=1e-13)
    check_order({s: formula(s) - exact[s] for s in SIZES}, formula(0) - exact[SIZES[0]])


@pytest.mark.parametrize("wedge", [0, 1])
def test_with_a_pointing_offset(wedge, alm, rng):  # noqa: F811
    """A detector moved on the sphere. ρ and δ shrink together. With wedge = 1, the offset rotates at the true angle."""
    rho, chi = Coeff("rho", real=True), Coeff("chi", real=True)
    x, f = rng.uniform(0, 2 * np.pi, (2, 7))
    theta, lon = 1.1, 0.6
    d = ideal.displace(rho, psi + wedge * phi + chi).shift_hwp(delta)

    def formula(rho_, size):
        known = {"rho": rho_, "chi": 0.7, "a": size, "q": Q}
        return sum(at_points(c, alm, np.array([theta]), np.array([lon]), known)[0] * np.exp(-1j * (n * x + m * f))
                   for (n, m), c in d._s.items())

    exact = {}
    for s in SIZES:
        true = true_angle(f, s)
        exact[s] = moved(alm, theta, lon, x + 2 * true, x + wedge * true + 0.7, s)
    check_order({s: formula(s, s) - exact[s] for s in SIZES}, formula(SIZES[0], 0) - exact[SIZES[0]])


# ---------------------------------------------------------------- maps


def solve(rows, right, couples):
    """{component: answer}. `rows` is (ψ from its own axis, φ) per detector, and `right` the TOD (samples on the last axis)."""
    columns = [np.stack([f(n * x + m * b) for n, m in couples for f in ((np.cos, np.sin) if n or m else (np.cos,))], -1)
               for x, b in rows]
    answer = np.einsum("...ij,...j->...i", np.linalg.pinv(np.concatenate(columns, -2)), np.concatenate(right, -1))
    out, at = {}, 0
    for c in couples:
        out[c] = answer[..., at] + (1j * answer[..., at + 1] if any(c) else 0)
        at += 2 if any(c) else 1
    return out


@pytest.mark.filterwarnings("ignore:this Basis does not solve for T")
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_maps_of_the_true_signal(case, fast, rng):
    """The analysis uses φ. With `fast`, φ takes 48 equally spaced values, so h with m ≠ 0 is exactly 0."""
    delta = a * (cos(2 * phi + q) + sin(4 * phi))                       # only two components, to keep the formulas short
    true_angle = lambda f, size: f + size * (np.cos(2 * f + Q) + np.sin(4 * f))
    dets, basis = CASES[case]
    M, values, matrix = random_mueller(rng, "hwp")
    samples, maps, hits = {}, {}, {}
    for det in dict.fromkeys(det for det, _ in dets):
        x, f = rng.uniform(0, 2 * np.pi, (2, 40 + 7 * (det or 0)))
        if fast:
            x = np.repeat(x[: 5 + (det or 0)], 48)
            f = 2 * np.pi * np.arange(x.size) / 48
        samples[det], hits[det] = (x, f), np.array([x.size])
        maps |= {Orientation("h", det=det)(n, m).name: np.array([np.exp(1j * (n * x + m * f)).mean()])
                 for n in range(5) for m in ((0,) if fast else range(-20, 21)) if (n, m) > (0, 0)}

    use = {det: Orientation("h", det=det, fast_hwp=fast) for det in samples}
    m = map_make([(use[det].rotate(-xi), M.signal(T, P, xi).shift_hwp(delta).rotate(-xi))
                  for det, xi in dets], basis)
    K = m.kernels(maps, hits)

    def formula(size):
        known = {**values, "a": size, "q": Q}
        return np.concatenate([value(m.component(*c), known, K) * np.ones(1) for c in basis.couples])

    def exact(size):
        rows = [(samples[det][0] - float(xi), samples[det][1]) for det, xi in dets]
        right = [tod(matrix, samples[det][0], true_angle(samples[det][1], size), float(xi), "hwp") for det, xi in dets]
        answer = solve(rows, right, basis.couples)
        return np.array([answer[c] for c in basis.couples])

    np.testing.assert_allclose(formula(0), exact(0), atol=1e-11)
    check_order({s: formula(s) - exact(s) for s in SIZES}, formula(0) - exact(SIZES[0]))


# ---------------------------------------------------------------- C_ℓ


@pytest.mark.parametrize("with_bb", [False, True])
def test_which_terms_of_the_spectra_are_complete(with_bb, sphere, rng, sky):
    """For an ideal HWP, the only missing δ² terms are κ, the full-sky mean of the second-order term of P̂, times C_ℓ (README).

    So TT is correct to δ². If the original BB is 0, the leakage from E to B is correct to δ² as well.
    """
    sky = {**sky, "BB": sky["BB"] * with_bb}
    error_model = a * (cos(phi + q) + cos(4 * phi))
    true = lambda f, s: f + s * (np.cos(f + Q) + np.cos(4 * f))
    shape = (*sphere.theta.shape, 12)
    x, f = rng.uniform(0, 2 * np.pi, shape), rng.uniform(0.2, 2.2, shape)    # uneven φ, so that κ has an imaginary part
    m = map_make((h, Mueller().signal(T, P).shift_hwp(error_model)), Basis.iqu(hwp=True))
    maps = {h(n, k).name: np.exp(1j * (n * x + k * f)).mean(-1)
            for n in range(5) for k in range(-13, 14) if (n, k) > (0, 0)}
    K = m.kernels(maps)
    k_lm = {atom.name: analyze(sphere, K[atom.name], atom.spin, 2 * LMAX) for atom in m._used()}

    def answers(signals):
        """From the TOD for T, Q, U = 1: {component: [(1, map of the response, spin, response to T, E, B)]}"""
        each = [solve([(x, f)], [s], ((0, 0), (2, 4))) for s in signals]
        out = {}
        for c in ((0, 0), (2, 4)):
            t, q_, u = (e[c] for e in each)
            out[c] = [(1, t, 0, {"T": 1}), (1, (q_ - 1j * u) / 2, 2, {"E": -1, "B": -1j}),
                      (1, (q_ + 1j * u) / 2, -2, {"E": -1, "B": 1j})]
        return out

    def exact(s):
        angle = 2 * x + 4 * true(f, s)
        r = answers([np.ones(shape), np.cos(angle), np.sin(angle)])
        t, p = r[0, 0], r[2, 4]
        pc = [(c, k.conj(), -n, {y: np.conj(v) for y, v in w.items()}) for c, k, n, w in p]
        cl = lambda x_, y_, spins: direct_cl(sphere, x_, y_, spins, LMAX, sky, LMAX)
        pp, px, tp, tt = cl(p, p, (2, 2)), cl(p, pc, (2, -2)), cl(t, p, (0, 2)), cl(t, t, (0, 0))
        return {"TT": tt.real, "EE": (pp + px).real / 2, "BB": (pp - px).real / 2, "EB": px.imag / 2, "TE": -tp.real,
                "TB": tp.imag}

    # the second-order term: minus (1/2)(4δ)² P e^{-i(2ψ+4φ)}. This is the full-sky mean of the response of its map to P
    slope = lambda s: -8 * (true(f, s) - f) ** 2
    second = answers([0 * f, slope(1) * np.cos(2 * x + 4 * f), slope(1) * np.sin(2 * x + 4 * f)])[2, 4][1][1]
    kappa = (sphere.w * second).sum() / (4 * np.pi)
    lost = {"TT": 0 * sky["TT"], "EE": 2 * kappa.real * sky["EE"], "BB": 2 * kappa.real * sky["BB"],
            "EB": kappa.imag * (sky["EE"] - sky["BB"]), "TE": kappa.real * sky["TE"], "TB": kappa.imag * sky["TE"]}

    # The mean over δ and -δ has no odd orders. If it is complete up to δ², the rest is δ⁴, which falls to 1/16.
    # The difference has no even orders. If the first order in δ is correct, the rest is δ³, which falls to 1/8
    spectra, truth = eb_spectra(m.P, m.T), {s: exact(s) for size in SIZES for s in (size, -size)}
    for name, formula in spectra.items():
        diff = {s: (truth[s][name] - formula.evaluate(LMAX, {"a": s, "q": Q}, sky, k_lm).real)[2:] for s in truth}
        even = {s: (diff[s] + diff[-s]) / 2 for s in SIZES}
        rest = {s: even[s] - s**2 * lost[name][2:] for s in SIZES}
        big, small = (np.linalg.norm(rest[s]) for s in SIZES)
        assert big / small == pytest.approx(16, rel=0.05)
        assert np.linalg.norm(diff[SIZES[0]] - diff[-SIZES[0]]) / np.linalg.norm(diff[SIZES[1]] - diff[-SIZES[1]]) == (
            pytest.approx(8, rel=0.05))
        if np.any(lost[name]):
            assert big < 0.01 * np.linalg.norm(even[SIZES[0]])            # the missing terms are really there
    if with_bb:
        return
    leaked = spectra["BB"].evaluate(LMAX, {"a": SIZES[1], "q": Q}, sky, k_lm).real[2:]
    np.testing.assert_allclose(leaked, truth[SIZES[1]]["BB"][2:], rtol=0.02)


# ---------------------------------------------------------------- cases that can be checked by hand


def test_components():
    for k in (1, 2, 3, 6):
        want = {(2, 4 + k): -1j * a * phase(-1, q) * P, (2, 4 - k): -1j * a * phase(1, q) * P}
        assert ideal.shift_hwp(a * cos(k * phi + q)) == ideal + SignalModel(want)
        assert ideal.shift_hwp(a * sin(k * phi + q)) == ideal.shift_hwp(a * cos(k * phi + q - pi / 2))
    b = a * sin(phi)
    moved_signal = A * cos(2 * phi + q) - 2 * A * b * sin(2 * phi + q)
    assert (ideal + A * cos(2 * phi + q)).shift_hwp(b) == ideal.shift_hwp(b) + moved_signal


def test_no_error_and_nothing_to_turn():
    d = ideal + A * cos(2 * phi + q)
    assert d.shift_hwp(0) == d.shift_hwp(0 * cos(2 * phi)) == d
    no_hwp = T + Re(P * cis(-2 * psi))
    assert no_hwp.shift_hwp(a * cos(2 * phi)) == no_hwp
    # rewriting along the axis of the detector may come before or after. Two errors can be added
    assert d.rotate(q).shift_hwp(delta) == d.shift_hwp(delta).rotate(q)
    b = eps * sin(3 * phi)
    assert d.shift_hwp(delta + b) - d == (d.shift_hwp(delta) - d) + (d.shift_hwp(b) - d)


def test_constant_error_needs_no_expansion():
    """Write a constant error as phi + Delta. In Mueller, give the elements in telescope coordinates."""
    D = Coeff("Delta", real=True)
    c, s = cos(4 * (phi + D)), sin(4 * (phi + D))
    leak = {"QI": eps * cos(4 * (phi + D) + q), "UI": eps * sin(4 * (phi + D) + q)}
    d = Mueller(QQ=c, UU=-c, QU=s, UQ=s, **leak, frame="telescope").signal(T, P)
    assert d == T + Re(P * cis(-(2 * psi + 4 * (phi + D)))) + eps * T * cos(4 * (phi + D) + q)


def test_fast_rotation_by_hand():
    """For a fast HWP, only the terms whose m match exactly remain."""
    fast, basis = Orientation("h", fast_hwp=True), Basis.iqu(hwp=True)
    maps = {k: map_make((fast, ideal.shift_hwp(a * cos(k * phi + q))), basis) for k in (1, 2, 3, 4, 5, 8)}
    for k in (1, 2, 3, 5):
        assert maps[k].T == T and maps[k].P == P
    leak = -1j * a * phase(1, q) * h(-2) * P
    assert maps[4].P == P and maps[4].T == T + leak + conj(leak)
    assert maps[8].T == T and maps[8].P == P + 2j * a * phase(-1, q) * h(4) * conj(P)
    # a 2f angle error moves a 2f synchronous signal to 4f, where it leaks
    m = map_make((fast, (ideal + A * cos(2 * phi)).shift_hwp(a * cos(2 * phi + q))), basis)
    assert m.P == P - 1j * A * a * phase(-1, q) * h(2)


def test_errors():
    for bad, words in ((psi, "phi"), (phi, "phi"), ("0.1", "phi")):
        with pytest.raises(TypeError, match=words):
            ideal.shift_hwp(bad)
    for bad, words in (
        (a * cos(2 * psi), "orientation psi"), (a * cos(phi + psi), "orientation psi"),
        (Coeff("c") * cos(phi), "must be real"), (a * cis(phi), "must be real"), (1j * cos(phi), "must be real"),
        (Coeff("b", real=True, ell=True) * cos(phi), "do not depend on ell"), (T * cos(phi), "only contain phi"),
        (h(0, 4) * cos(phi), "only contain phi"),
        (a, r"phi \+ Delta"), (0.1, r"phi \+ Delta"), (a * cos(phi) + eps, r"phi \+ Delta"),
        (a * cos(phi) * cos(phi), r"phi \+ Delta"),
    ):
        with pytest.raises(ValueError, match=words):
            ideal.shift_hwp(bad)
