"""Map-making, compared with a real least-squares fit to simulated TOD in every pixel.

The fit is just of d = Σ_c (A_c cos θ_c + B_c sin θ_c) with θ_c = nψ + mφ, and uses neither h_n nor K.
"""

import re
import warnings

import numpy as np
import pytest

from direct import direct_cl
from latex_value import Reader
from spinspec import (Basis, Coeff, Mueller, Orientation, Re, Sky, cis, conj, cos, eb_spectra, map_make, phi, pi,
                      power_spectrum, psi, sin)
from spinspec.algebra import ONE, Expr, Factor
from spinspec.map_making import scan_value
from spinspec.numeric import conjugate_alm, cross_spectrum
from test_eth import number, response
from test_numeric import LMAX, close

# some cases solve only for Q, U without differencing (test_warning_when_the_intensity_is_left tests the warning itself)
pytestmark = pytest.mark.filterwarnings("ignore:this Basis does not solve for T")

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
h1, h2 = (Orientation("h", det=i) for i in (1, 2))
g = {i: Coeff("g", real=True, det=i) for i in (1, 2)}
rho, chi = Coeff("rho", real=True, latex=r"\rho"), Coeff("chi", real=True, latex=r"\chi")
turn = Coeff("a", real=True, latex=r"\alpha")
VALUES = {"g[1]": 0.05, "g[2]": -0.13, "rho": 0.3, "chi": 0.7, "a": 0.4}

ideal = T + Re(P * cis(-2 * psi))
with_hwp = T + Re(P * cis(-(2 * psi + 4 * phi)))
offset, offset_hwp = (d.displace(rho, psi + chi) for d in (ideal, with_hwp))
odd = Basis.iqu().extend([(1, 0)])

# name: ((h, rotation angle, d) for each detector, components to solve for)
CASES = {
    "offset": ([(h, 0, offset)], Basis.iqu()),
    "offset, QU": ([(h, 0, offset)], Basis.qu()),
    "offset, n = 0, 1, 2": ([(h, 0, offset)], odd),
    "offset, HWP": ([(h, 0, offset_hwp)], Basis.iqu(hwp=True)),
    "pair": ([(h, 0, (1 + g[1]) * offset), (h, pi / 2, (1 + g[2]) * ideal)], Basis.iqu()),
    "pair, both offset": ([(h, 0, (1 + g[1]) * offset), (h, pi / 2, (1 + g[2]) * offset)], Basis.iqu()),
    "pair, QU": ([(h, 0, (1 + g[1]) * offset), (h, pi / 2, (1 + g[2]) * ideal)], Basis.qu()),
    "general angle": ([(h, 0, (1 + g[1]) * offset), (h, turn, (1 + g[2]) * ideal)], Basis.iqu()),
    "two scans": ([(h1, 0, (1 + g[1]) * offset), (h2, 0, (1 + g[2]) * ideal)], Basis.iqu()),
    "two scans, n = 0, 1, 2": ([(h1, 0, offset), (h2, 0, (1 + g[2]) * ideal)], odd),
    "0, 60, 120 degrees": ([(h, i * pi / 3, (1 + g[1] * (i == 1)) * offset) for i in range(3)], Basis.iqu()),
    "0, 60, 90 degrees, QU": ([(h, a, (1 + g[1] * (a == 0)) * offset) for a in (0, pi / 3, pi / 2)], Basis.qu()),
    "two pairs": ([(h1, 0, (1 + g[1]) * offset), (h1, pi / 2, offset), (h2, pi / 4, (1 + g[2]) * ideal)], Basis.iqu()),
}


def build(case, name="K"):
    dets, basis = CASES[case]
    return map_make([(x.rotate(a), d) for x, a, d in dets], basis, name)


def number_of(angle):
    return VALUES["a"] if angle is turn else float(getattr(angle, "terms", {}).get(((), None, ONE), angle))


# ---------------------------------------------------------------- simulated TOD


def scan(case, rng, shape=()):
    """{number of h: (ψ, φ, hit or not)}. Hits differ from pixel to pixel. Detectors of one focal plane share the samples."""
    out = {}
    for x, _, _ in CASES[case][0]:
        if x.det not in out:
            most = 12
            hit = np.arange(most) < rng.integers(7, most + 1, shape)[..., None]
            out[x.det] = (*rng.uniform(0, 2 * np.pi, (2, *shape, most)), hit)
    return out


def average(x, hit):
    return (x * hit).sum(-1) / hit.sum(-1)


def h_maps(case, samples):
    """{name of h: ⟨e^{i(nψ+mφ)}⟩ in every pixel}, and the hits."""
    hwp = "HWP" in case
    maps = {Orientation("h", det=det)(n, m).name: average(np.exp(1j * (n * a + m * b)), hit)
            for det, (a, b, hit) in samples.items()
            for n in range(0, 8) for m in (range(-12, 13, 4) if hwp else (0,)) if n > 0 or m > 0}
    return maps, {det: hit.sum(-1) for det, (_, _, hit) in samples.items()}


def least_squares(case, samples):
    """{solved component c: {(detector, component k): answer for d_i = e^{-i(kψ)} alone}}. (0, 0) is T, others are Z = Q + iU."""
    dets, basis = CASES[case]
    waves = {i: sorted(d._s) for i, (_, _, d) in enumerate(dets)}
    rows, right = [], []
    for i, (x, turned, _) in enumerate(dets):
        a, b, hit = samples[x.det]
        a = a + number_of(turned)
        theta = lambda c: c[0] * a + c[1] * b
        columns = [f(theta(c)) for c in basis.couples for f in ((np.cos, np.sin) if any(c) else (np.cos,))]
        rows.append(np.stack(columns, -1) * hit[..., None])
        right.append(np.stack([np.exp(-1j * theta(k)) * (i == j) for j in waves for k in waves[j]], -1) * hit[..., None])
    A, y = np.concatenate(rows, -2), np.concatenate(right, -2)
    answer, out, at = np.linalg.pinv(A) @ y, {}, 0
    for c in basis.couples:
        z = answer[..., at, :] + (1j * answer[..., at + 1, :] if any(c) else 0)
        at += 2 if any(c) else 1
        out[c] = {jk: z[..., q] for q, jk in enumerate((j, k) for j in waves for k in waves[j])}
    return out


class SkyValues:
    """Values of the sky fields at one point (also of fields with ð, as separate values). Only conjugates are related."""

    def __init__(self, rng):
        self.rng, self.known = rng, {}

    def __call__(self, f):
        if f not in self.known:
            v = complex(*self.rng.normal(size=2))
            self.known[f] = v if f.conjugate() != f else v.real
            self.known[f.conjugate()] = np.conj(self.known[f])
        return self.known[f]

    def expr(self, x, fields=None):
        total = 0
        for (scans, sky, _), c in x.terms.items():
            v = complex(c.subs({s: VALUES[str(s)] for s in c.free_symbols}))
            for f in scans:
                v = v * (np.conj(fields[f.atom.name]) if f.conj else fields[f.atom.name])
            total = total + v * (self(sky) if sky else 1)
        return total


@pytest.mark.parametrize("case", CASES)
def test_maps_are_the_least_squares_solution(case, rng):
    m, samples, sky = build(case), scan(case, rng, (3, 2)), SkyValues(rng)
    K = m.kernels(*h_maps(case, samples), VALUES)
    dets, basis = CASES[case]
    for c, answer in least_squares(case, samples).items():
        want = sum(r * sky.expr(dets[i][2].component(*k)) for (i, k), r in answer.items())
        x = m.component(*c)
        assert x.spin == c[0]
        np.testing.assert_allclose(np.broadcast_to(sky.expr(x, K), (3, 2)), want, atol=1e-11)
        np.testing.assert_allclose(np.broadcast_to(sky.expr(m.component(-c[0], -c[1]), K), (3, 2)), want.conj(), atol=1e-11)


@pytest.mark.parametrize("case", ["offset", "two scans"])
def test_equations_are_those_of_SBM(case, rng):
    """SBM: A_ij = w_i w_j h_{n_i-n_j}, b_i = w_i ⟨d e^{i n_i ψ}⟩, w = 1 for (0,0) and 1/2 otherwise. Unknowns: T, P, P*."""
    m, samples, sky = build(case), scan(case, rng), SkyValues(rng)
    A, b = np.zeros((3, 3), complex), np.zeros(3, complex)
    order, w = m.basis.full, np.array([1, 0.5, 0.5])
    assert order == ((0, 0), (2, 0), (-2, 0))
    for x, _, d in CASES[case][0]:
        a, _, hit = samples[x.det]
        a = a[hit]
        tod = sum(sky.expr(d.component(*k)) * np.exp(-1j * k[0] * a) for k in d._s)
        for i, (n, _) in enumerate(order):
            b[i] += w[i] * (tod * np.exp(1j * n * a)).sum()
            for j, (l, _) in enumerate(order):
                A[i, j] += w[i] * w[j] * np.exp(1j * (n - l) * a).sum()
    t, p, pc = np.linalg.solve(A, b)
    K = m.kernels(*h_maps(case, samples))
    assert sky.expr(m.T, K) == pytest.approx(t, abs=1e-12)
    assert sky.expr(m.P, K) == pytest.approx(p, abs=1e-12)
    assert sky.expr(conj(m.P), K) == pytest.approx(pc, abs=1e-12)


def test_unsolvable_pixels_are_nan():
    a = np.array([[0.1, 1.2, 2.9, 4.0], [0.1, 0.1, 0.1, 0.1], [np.nan] * 4])  # the second has a single orientation
    K = build("offset").kernels({h(n).name: np.exp(1j * n * a).mean(-1) for n in range(1, 8)})
    for v in K.values():
        assert list(np.isnan(v)) == [False, True, True]


def test_pixels_without_hits():
    """In pixels without hits, h may be 0 or NaN, with the same result."""
    a, b = np.array([[0.1, 1.2, 2.9, 4.0]] * 4), np.array([[0.7, 1.9, 3.3, 5.0]] * 4)
    maps = lambda x, a: {x(n).name: np.exp(1j * n * a).mean(-1) for n in range(1, 8)}
    for empty in (0, np.nan):
        blank = lambda m, gone: {k: np.where(gone, empty, v) for k, v in m.items()}
        one = build("offset")
        full, K = one.kernels(maps(h, a)), one.kernels(blank(maps(h, a), [0, 1, 0, 0]), np.array([4, 0, 4, 4]))
        for k in K:
            np.testing.assert_array_equal(np.isnan(K[k]), [False, True, False, False])
            np.testing.assert_allclose(K[k][[0, 2, 3]], full[k][[0, 2, 3]], atol=1e-14)
        two = build("two scans")
        h_all = {**blank(maps(h1, a), [0, 1, 0, 1]), **blank(maps(h2, b), [0, 0, 1, 1])}
        K = two.kernels(h_all, {1: np.array([4, 0, 4, 0]), 2: np.array([4, 4, 0, 0])})
        k = K["K[1](2,0;1,0)"]
        assert np.isnan(k[3]) and k[1] == 0  # no hits at all. With only detector 2, nothing comes from detector 1
        np.testing.assert_allclose(k[2], full["K(2,0;1,0)"][2], atol=1e-14)  # only detector 1


# ---------------------------------------------------------------- form of the results


def test_ideal_detector_gives_back_the_sky():
    for basis in (Basis.iqu(), odd):
        m = map_make((h, ideal), basis)
        assert m.T == T and m.P == P and m.definitions() == []
    assert map_make([(h1, ideal), (h2, ideal)], Basis.iqu()).P == P
    assert map_make((h, with_hwp), Basis.iqu(hwp=True)).P == P


def test_odd_terms_vanish_when_they_are_solved():
    """First-order leakage of an offset only enters n = 1, 3, so solving for these as well gives T̂ = T and P̂ = P."""
    m = map_make((h, offset), odd.extend([(3, 0)]))
    assert m.T == T and m.P == P and m.component(1) == 2 * offset.component(1)


def rule_of(m, name):
    """The definitions of K in the solved formulas."""
    return next(a for a in m._used() if a.name == name).rule


def test_kernels_by_hand():
    m = build("offset, QU")
    top, bottom = rule_of(m, "K(2,0;0,0)").fraction()
    assert top == h(2) - h(4) * h(-2) and bottom == 1 - h(4) * h(-4)
    top, bottom = rule_of(build("offset"), "K(2,0;1,0)").fraction()
    assert bottom == 1 - 2 * h(2) * h(-2) - h(4) * h(-4) + h(2) ** 2 * h(-4) + h(-2) ** 2 * h(4)
    assert top == (h(4) * h(-2) - h(2)) * h(-1) + (1 - h(2) * h(-2)) * h(1) + (h(2) ** 2 - h(4)) * h(-3)


def test_orthogonal_pair_by_hand():
    """For an orthogonal pair, T and Q, U separate, and the leakage of a gain mismatch needs only K^{(1)}."""
    m = map_make([(h, (1 + g[1]) * ideal), (h.rotate(pi / 2), (1 + g[2]) * ideal)], Basis.iqu())
    assert m.system.block((2, 0)) == ((2, 0), (-2, 0)) and m.system.block((0, 0)) == ((0, 0),)
    (scans, sky, _), c = next((k, c) for k, c in m.P.terms.items() if k[0])
    assert scans[0].atom.name == "K[1](2,0;0,0)" and sky.latex == "T" and len(m.P.terms) == 2
    assert c.expand() == (2 * (g[1] - g[2]) * T).terms[(), sky, ONE].expand()
    # the same if only Q, U are solved for
    only = map_make([(h, (1 + g[1]) * ideal), (h.rotate(pi / 2), (1 + g[2]) * ideal)], Basis.qu())
    assert only.P.latex() == m.P.latex() and only.definitions(only.P) == m.definitions(m.P)
    assert m.definitions(m.P) == [
        r"K^{(1)}_{2,0} = \frac{1}{2}\, \frac{{}_{2,0}\tilde{h} - {}_{-2,0}\tilde{h}\, {}_{4,0}\tilde{h}}"
        r"{1 - \left| {}_{4,0}\tilde{h} \right|^{2}}"
    ]


# ---------------------------------------------------------------- the difference of an orthogonal pair


seen_at_90 = T + Re(P * cis(-2 * (psi + pi / 2)))              # the second signal, written along the axis of the first


def orthogonal_pair(d1, d2, first=0):
    return [(h.rotate(first), d1), (h.rotate(first + pi / 2), d2)]


plate = Mueller(QI=rho * cos(4 * phi + chi), UI=rho * sin(4 * phi + chi), frame="telescope")
behind_plate = lambda i, xi: (1 + g[i]) * plate.signal(T, P, xi).rotate(-xi)
# name: (orthogonal pair, components to solve for). Each d is written along the axis of its own detector
PAIRS = {
    "QU": (orthogonal_pair((1 + g[1]) * offset, (1 + g[2]) * ideal), Basis.qu()),
    "IQU": (orthogonal_pair((1 + g[1]) * offset, (1 + g[2]) * ideal), Basis.iqu()),
    "QU and n = 1": (orthogonal_pair((1 + g[1]) * offset, (1 + g[2]) * offset), Basis.qu().extend([(1, 0)])),
    "turned": (orthogonal_pair((1 + g[1]) * offset, (1 + g[2]) * ideal, turn), Basis.qu()),
    "HWP": ([(h.rotate(-x), behind_plate(i, x)) for i, x in ((1, turn), (2, turn + pi / 2))], Basis.qu(hwp=True)),
}


@pytest.mark.parametrize("case", PAIRS)
def test_difference_is_the_least_squares_solution(case, rng):
    """Make a TOD for each detector, and fit cos and sin to half of their difference."""
    data, basis = PAIRS[case]
    m, sky = map_make(data, basis, difference=True), SkyValues(rng)
    a, b = rng.uniform(0, 2 * np.pi, (2, 4, 15))
    maps = {h(n, k).name: np.exp(1j * (n * a + k * b)).mean(-1) for n in range(8) for k in range(-12, 13) if (n, k) > (0, 0)}
    K = m.kernels(maps, np.full(4, 15), VALUES)

    axes = [a + float(x.angle.terms.get(((), None, ONE), ONE * 0).subs({s: VALUES[str(s)] for s in x.angle.symbols}))
            for x, _ in data]
    tod = [sum(sky.expr(s) * np.exp(-1j * (n * axis + k * b)) for (n, k), s in d._s.items()).real
           for axis, (_, d) in zip(axes, data)]
    difference = (tod[0] - tod[1]) / 2
    waves = [f(n * axes[0] + k * b) for n, k in basis.couples for f in ((np.cos, np.sin) if (n, k) != (0, 0) else (np.cos,))]
    want = (np.linalg.pinv(np.stack(waves, -1)) @ difference[..., None])[..., 0]
    for c in basis.couples:
        z = want[:, 0] if c == (0, 0) else want[:, 0] + 1j * want[:, 1]
        want = want[:, 1 if c == (0, 0) else 2:]
        np.testing.assert_allclose(sky.expr(m.component(*c), K), z, atol=1e-11)

    # if T, Q, U are solved for, Q, U of the difference equal the P̂ of solving together without differencing
    if case in ("QU", "turned", "HWP"):
        for both in (basis, Basis.iqu(hwp=case == "HWP")):
            other = map_make(data, both)
            np.testing.assert_allclose(sky.expr(m.P, K), sky.expr(other.P, other.kernels(maps, np.full(4, 15), VALUES)), atol=1e-11)


def test_difference_by_hand():
    """The same as a difference written along the first axis alone. An offset direction χ from it is χ - 90° from the second."""
    a1, a2 = (Coeff("chi", real=True, latex=r"\chi", det=i) for i in (1, 2))
    d1, d2 = ideal.displace(rho, psi + a1), seen_at_90.displace(rho, psi + a2)
    own = ideal.displace(rho, psi + a2 - pi / 2)
    for basis in (Basis.qu(), Basis.iqu(), Basis.qu().extend([(1, 0)])):
        by_hand = map_make((h, (d1 - d2) / 2), basis)
        m = map_make(orthogonal_pair(d1, own), basis, difference=True)
        assert m.signals == by_hand.signals and m.definitions() == by_hand.definitions()
        assert all(m.component(*c) == by_hand.component(*c) for c in basis.couples)
        assert m.P.latex() == by_hand.P.latex()


def test_gain_mismatch_with_and_without_the_intensity():
    """The table in the README. If T is also fitted to the difference, gain mismatch leaks into T̂, and not into P̂."""
    data = orthogonal_pair((1 + g[1]) * ideal, (1 + g[2]) * ideal)
    polarization = (1 + (g[1] + g[2]) / 2) * P
    m = map_make(data, Basis.qu(), difference=True)
    (kernel,) = m._used()
    assert m.P == polarization + (g[1] - g[2]) * Expr({((Factor(kernel),), None, ONE): ONE}) * T
    m = map_make(data, Basis.iqu(), difference=True)
    assert m.T == (g[1] - g[2]) / 2 * T and m.P == polarization
    assert map_make(orthogonal_pair(ideal, ideal), Basis.qu(), difference=True).P == P


@pytest.mark.parametrize("data, words", [
    ((h, ideal), "difference of two detectors"),
    ([(h, ideal)] * 3, "difference of two detectors"),
    ([(h1, ideal), (h2.rotate(pi / 2), ideal)], "scan with the same h"),
    ([(h, ideal), (Orientation("h", fast_hwp=True).rotate(pi / 2), ideal)], "scan with the same h"),
    ([(h, ideal), (h, ideal)], "90°"),                       # without the rotation, P would cancel
    ([(h, ideal), (h.rotate(pi / 4), ideal)], "90°"),
    ([(h, ideal), (h.rotate(turn), ideal)], "90°"),
])
def test_difference_needs_an_orthogonal_pair(data, words):
    with pytest.raises(ValueError, match=words):
        map_make(data, Basis.qu(), difference=True)


b1, b2 = (Coeff("b", real=True, ell=True, det=i) for i in (1, 2))
LEFT = {
    "one": (h, ideal),
    "one, with an error": (h, (1 + g[1]) * offset),
    "one, with a beam and a scale": (h, 1e-6 * b1 * ideal),
    "two scans": [(h1, ideal), (h2, ideal)],
    "45 degrees": [(h, ideal), (h.rotate(pi / 4), ideal)],
    "a pair and one": [*[(x, ideal) for x in (h1, h1.rotate(pi / 2))], (h2, ideal)],
}
CANCELLED = {
    "pair": orthogonal_pair((1 + g[1]) * ideal, (1 + g[2]) * offset),
    "difference by hand": (h, ((1 + g[1]) * ideal - seen_at_90) / 2),
    "difference by hand, numbers": (h, (1.01 * ideal - 0.98 * seen_at_90) / 2),
    "difference by hand, beams": (h, (b1 * ideal - b2 * seen_at_90) / 2),
    "0, 60, 120 degrees": [(h.rotate(i * pi / 3), ideal) for i in range(3)],
    "no intensity": (h, ideal - T),
}


def test_warning_when_the_intensity_is_left():
    """Neither solving for T nor taking a difference. In the limit of a fast HWP, T does not leak."""
    def count(*args, **options):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            map_make(*args, **options)
        return sum(x.category is UserWarning and "difference=True" in str(x.message) for x in seen)

    assert {k: count(x, Basis.qu()) for k, x in LEFT.items()} == dict.fromkeys(LEFT, 1)
    assert {k: count(x, Basis.qu()) for k, x in CANCELLED.items()} == dict.fromkeys(CANCELLED, 0)
    assert all(count(x, Basis.iqu()) == 0 for x in LEFT.values())
    assert count(orthogonal_pair(ideal, ideal), Basis.qu(), difference=True) == 0
    assert count((h, with_hwp), Basis.qu(hwp=True)) == 1
    assert count((Orientation("h", fast_hwp=True), with_hwp), Basis.qu(hwp=True)) == 0
    # if (1, 0) is solved for too, T does not cancel even for an orthogonal pair
    assert count(CANCELLED["pair"], Basis.qu().extend([(1, 0)])) == 1


def test_four_detectors_need_no_matrix():
    """Four detectors at 0°, 45°, 90°, 135° have H = 1, and the answer is the average of 2⟨d e^{2iψ}⟩."""
    data = [(h.rotate(i * pi / 4), (1 + g[1 + i % 2]) * ideal) for i in range(4)]
    m = map_make(data, Basis.iqu())
    mean = sum(d.project(x, 2) for x, d in data) / 2
    (rule,) = {a.rule for a in m._used()}
    top, bottom = rule.fraction()
    assert bottom == 1 and top == h(4)
    assert mean == (1 + (g[1] + g[2]) / 2) * P + (g[1] - g[2]) / 2 * h(4) * conj(P)
    # the same formula after inserting K = h4/4
    factor = {s.latex: c for (scans, s, _), c in m.P.terms.items() if scans}
    assert (sum(factor.values()) / 4 - (g[1] - g[2]).terms[(), None, ONE] / 2).expand() == 0 and list(factor) == ["P^{*}"]


@pytest.mark.parametrize("n", [3, 5, 7])
def test_equally_spaced_detectors_leave_no_zero_terms(n):
    """For detectors that divide 180° evenly, leakage of T and P* cancels. Terms that are 0 appear neither in P̂ nor in C_ℓ."""
    dets = [(h.rotate(i * pi / n), (1 + g[1]) * ideal) for i in range(n)]
    mean = 2 * sum(d.project(x, 2) for x, d in dets) / n
    for pol in (mean, map_make(dets, Basis.iqu()).P, map_make(dets, Basis.qu()).P):
        assert pol == (1 + g[1]) * P and len(pol.terms) == 1
        assert [p.kind for p in power_spectrum(pol).pieces] == ["direct"]
    # if the gain of one detector differs, only that difference leaks
    m = map_make([(x, (1 + g[1] * (i == 0)) * ideal) for i, (x, _) in enumerate(dets)], Basis.iqu())
    leak = {s.latex: c for (scans, s, _), c in m.P.terms.items() if scans}
    assert leak == {"T": 2 * g[1].terms[(), None, ONE], "P^{*}": g[1].terms[(), None, ONE]}


def test_right_angles_leave_the_joint_solution():
    """Solving an orthogonal pair together is written in the same form as the difference (K^{(1)} is half the K of that)."""
    a1, a2 = (Coeff("chi", real=True, latex=r"\chi", det=i) for i in (1, 2))
    pair = orthogonal_pair(ideal.displace(rho, psi + a1), ideal.displace(rho, psi + a2 - pi / 2))
    text = map_make(pair, Basis.qu()).P.latex()
    assert r"\frac{\pi}{2}" not in text and r"\rho \left(e^{i \chi^{(1)}} - e^{i \chi^{(2)}}\right)" in text


def test_errors():
    with pytest.raises(ValueError, match="appears twice"):
        Basis.iqu().extend([(-2, 0)])
    with pytest.raises(ValueError, match="not among the solved components"):
        Basis(((0, 0),), (2, 0))
    with pytest.raises(ValueError, match="was not solved for"):
        build("offset, QU").T
    with pytest.raises(ValueError, match="polarization"):
        map_make((h, ideal), Basis(((0, 0), (2, 0)))).P
    with pytest.raises(TypeError, match="map_make"):
        map_make([h, ideal], Basis.iqu())
    with pytest.raises(TypeError, match="Basis"):
        map_make((h, ideal), [(0, 0), (2, 0)])
    with pytest.raises(ValueError, match="is not real"):
        map_make((h, T + P * cis(-2 * psi)), Basis.iqu())
    with pytest.raises(KeyError, match="hits"):
        build("two scans").kernels({})
    with pytest.raises(TypeError, match="per detector"):
        build("two scans").kernels({}, np.ones(3))
    with pytest.raises(KeyError, match="h\\("):
        build("offset").kernels({})
    with pytest.raises(ValueError, match="number the separate scans"):
        map_make([(h, ideal), (Orientation("k"), ideal)], Basis.iqu())
    # K from different solved components cannot be mixed under the same name
    a, b = build("offset").P, build("offset, QU").P
    with pytest.raises(ValueError, match="different definitions"):
        power_spectrum(a, b)
    assert power_spectrum(a, build("offset, QU", name="L").P).pieces


# ---------------------------------------------------------------- LaTeX of the definitions of K


def read_matrix(text, values):
    """Value of \\begin{pmatrix} … \\end{pmatrix}."""
    body = re.search(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", text)[1]
    read = lambda s: Reader(values, None, None).read("x = " + s)({})
    return np.array([[read(x) for x in row.split("&")] for row in body.split(r"\\")], complex)


@pytest.mark.parametrize("case", CASES)
def test_printed_definitions_have_the_right_value(case, rng):
    m, samples = build(case), scan(case, rng)
    maps, hits = h_maps(case, samples)
    K = m.kernels(maps, hits, VALUES)
    values = {r"\alpha": VALUES["a"]}
    n_all = sum(hits[x.det] for x, _, _ in CASES[case][0])
    for det, n in hits.items():
        values[f"w^{{({det})}}"] = n / n_all
        for n, k in ((n, k) for n in range(-7, 8) for k in (range(-12, 13, 4) if "HWP" in case else (0,)) if (n, k) != (0, 0)):
            x = Orientation("h", det=det)(n, k)
            values[x.latex()] = scan_value(x, maps, {})
    lines, seen = m.definitions(), set()
    if m.system.independent:  # the definition of h^{(tot)}
        total = lines.pop(0)
        for n in range(-7, 8):
            text = total.replace("n,m", f"{n},0").replace("i n", f"i \\left({n}\\right)")
            if n:
                values[text.split(" = ")[0]] = Reader(values, None, None).read(text)({})
    H = None
    want = {a.latex: K[a.name] for a in m._used()}
    for line in lines:
        name = line.split(" = ")[0]
        if name == "H":
            H = read_matrix(line, values)
        elif name.startswith("D"):
            values[name] = Reader(values, None, None).read(line)({})
        else:
            if "H^{-1}" in line:
                n = tuple(map(int, re.search(r"\\right\]_\{(-?\d+),(-?\d+)\}$", line).groups()))
                got = np.linalg.solve(H, read_matrix(line, values))[m.basis.full.index(n), 0]
            else:
                got = Reader(values, None, None).read(line)({})
            assert got == pytest.approx(want[name], abs=1e-12)
            seen.add(name)
    assert seen == set(want)
    only = m.definitions(m.component(*m.basis.couples[-1]))
    assert set(only) <= set(m.definitions())


# ---------------------------------------------------------------- C_ℓ


def analyze(sphere, values, spin, L):
    a = np.zeros((L + 1, 2 * L + 1), complex)
    for (l, m), y in sphere.y(spin, L).items():
        a[l, L + m] = (sphere.w * y.conj() * values).sum()
    return a


@pytest.mark.parametrize("case", ["offset", "pair, QU", "two scans"])
def test_spectra_from_the_tod(case, sphere, rng, sky):
    """End to end: samples at every point of the sphere → least-squares maps → C_ℓ, against h → K → the derived formula."""
    m, samples = build(case), scan(case, rng, sphere.theta.shape)
    dets, answers = CASES[case][0], least_squares(case, samples)
    K = m.kernels(*h_maps(case, samples), VALUES)
    # only K at ℓ ≤ 2 LMAX matters for direct integration
    k_lm = {a.name: analyze(sphere, K[a.name], a.spin, 2 * LMAX) for a in m._used()}

    def direct_terms(c, conjugate=False):
        out = []
        for (i, k), r in answers[c].items():
            x = dets[i][2].component(*k)
            if conjugate:  # P̂* = Σ R* S*
                x, r = conj(x), r.conj()
            out += [(number(c_, x, VALUES)[0], r, s.spin, response(s, filt, x, VALUES)) for (_, s, filt), c_ in x.terms.items()]
        return out

    p, pc = direct_terms((2, 0)), direct_terms((2, 0), True)
    pp, px = (direct_cl(sphere, p, y, (2, t), LMAX, sky, LMAX) for y, t in ((p, 2), (pc, -2)))
    out = {k: v.evaluate(LMAX, VALUES, sky, k_lm) for k, v in eb_spectra(m.P).items()}
    close(out["EE"], (pp.real + px.real) / 2)
    close(out["BB"], (pp.real - px.real) / 2)
    # the samples are random, so EB is small, but still well above the errors
    assert np.abs(px.imag).max() > 1e-5
    np.testing.assert_allclose(out["EB"], px.imag / 2, atol=1e-13, rtol=0)
    if (0, 0) in answers:
        t = direct_terms((0, 0))
        close(power_spectrum(m.T).evaluate(LMAX, VALUES, sky, k_lm), direct_cl(sphere, t, t, (0, 0), LMAX, sky, LMAX))
        close(power_spectrum(m.T, m.P).evaluate(LMAX, VALUES, sky, k_lm), direct_cl(sphere, t, p, (0, 2), LMAX, sky, LMAX))


@pytest.mark.parametrize("case", ["pair", "two scans"])
def test_the_printed_spectrum_has_the_right_value(case, random_alm, sky):
    m = build(case)
    atoms = m._used()
    k_lm = {a.name: random_alm(a.spin, LMAX + 1) for a in atoms}
    for a in atoms:
        if a.real:  # a_lm of a real field
            k_lm[a.name] = (k_lm[a.name] + conjugate_alm(k_lm[a.name], 0)) / 2
    labels = {f.latex: k_lm[a.name] if not f.conj else conjugate_alm(k_lm[a.name], a.spin)
              for a in atoms for f in (Factor(a), Factor(a, True))}
    fields = {f.latex: f for x in (T, P) for (_, s, _) in x.terms for c in (s, s.conjugate())
              for f in (Factor(s.atom, c.conj, k) for k in range(-2, 3))}

    def sky_cl(a, b):
        a, b = ({x: np.ones(LMAX + 1)} if x in "EB" else response(fields[x], ONE, T, {}) for x in (a, b))
        return sum(r * np.conj(q) * sky.get(x + y, sky.get(y + x, 0 * r)) for x, r in a.items() for y, q in b.items())

    names = {info[1]: VALUES[info[0]] for info in {**m.P.symbols, **m.T.symbols}.values()}
    mean = lambda name: labels[name][0, LMAX + 1] / np.sqrt(4 * np.pi)
    read = Reader(names, lambda a, b: cross_spectrum(labels[a], labels[b]), sky_cl, mean, LMAX + 1, LMAX).read
    for cl in (*eb_spectra(m.P).values(), power_spectrum(m.T), power_spectrum(m.P)):
        want = cl.evaluate(LMAX, VALUES, sky, k_lm)[3]
        assert read(cl.latex(expand=True))({r"\ell": 3}) == pytest.approx(want, rel=1e-11)
