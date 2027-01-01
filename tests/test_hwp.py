"""Signals made from the Mueller matrix and the emission of an HWP, and the limit of a fast HWP.

They are compared with simulated TOD, made by multiplying the 3×3 matrices and adding the emission vector, and with maps from
a least-squares fit of cos and sin to it. This uses none of the complex a, b, c, κ, nor h or K.
"""

import numpy as np
import pytest

from spinspec import (Basis, Coeff, Mueller, Orientation, Re, SignalModel, Sky, cis, conj, cos, eth, eth_bar, map_make,
                      phase, phi, pi, power_spectrum, psi, sin)

T, P = Sky("T", 0, real=True), Sky("P", 2)
eps, q, xi = (Coeff(x, real=True) for x in ("eps", "q", "xi"))
NAMES = [x + y for x in "IQU" for y in ("I", "Q", "U", "")]      # the last ones are the sky-independent I, Q, U
TQU = np.array([1.3, -0.4, 0.9])
ideal = T + Re(P * cis(-(2 * psi + 4 * phi)))


def value(x, coeffs, fields=None):
    """Value of an expression with only T and P."""
    sky, total = {"T": TQU[0], "P": TQU[1] + 1j * TQU[2]}, 0
    for (scan, s, _), c in x.terms.items():
        v = complex(c.subs({a: coeffs[str(a)] for a in c.free_symbols}))
        for f in (*scan, *((s,) if s else ())):
            a = sky[f.atom.name] if f is s else fields[f.atom.name]
            v = v * (np.conj(a) if f.conj else a)
        total = total + v
    return total


def signal_value(d, a, b, coeffs):
    return sum(value(s, coeffs) * np.exp(-1j * (n * a + m * b)) for (n, m), s in d._s.items())


# ---------------------------------------------------------------- signals from the plain matrices


def turn(a):
    one, c, s = np.ones_like(a), np.cos(2 * a), np.sin(2 * a)
    return np.moveaxis(np.array([[one, 0 * a, 0 * a], [0 * a, c, s], [0 * a, -s, c]]), (0, 1), (-2, -1))


def random_mueller(rng, frame):
    """A matrix far from ideal and an emission, varying at 1f, 2f, 4f. (Mueller, coefficients, φ → [M | emission])."""
    values = {f"{x}{i}": v for x in NAMES for i, v in enumerate(rng.uniform(-0.4, 0.4, 7))}
    elements = {}
    for x in NAMES:
        m0, m1, m2, m4, p1, p2, p4 = (Coeff(f"{x}{i}", real=True) for i in range(7))
        elements[x] = m0 + m1 * sin(phi + p1) + m2 * cos(2 * phi + p2) + m4 * cos(4 * phi + p4)

    def matrix(f):
        out = []
        for x in NAMES:
            m0, m1, m2, m4, p1, p2, p4 = (values[f"{x}{i}"] for i in range(7))
            out.append(m0 + m1 * np.sin(f + p1) + m2 * np.cos(2 * f + p2) + m4 * np.cos(4 * f + p4))
        return np.moveaxis(np.array(out).reshape(3, 4, *np.shape(f)), (0, 1), (-2, -1))

    return Mueller(**elements, frame=frame), values, matrix


def tod(matrix, a, b, angle, frame):
    """(1, cos 2ξ, sin 2ξ) R(φ)^T [M R(φ) R(ψ) (T, Q, U) + emission]. In telescope coordinates, R(φ) is not needed."""
    plate = turn(b) if frame == "hwp" else np.eye(3)
    m = matrix(b)
    out = np.einsum("tij,tjk,k->ti", m[..., :3] @ plate, turn(a), TQU) + m[..., 3]
    return np.einsum("i,tji,tj->t", [1, np.cos(2 * angle), np.sin(2 * angle)], np.broadcast_to(plate, (*a.shape, 3, 3)), out)


@pytest.mark.parametrize("frame", ["hwp", "telescope"])
def test_signal_is_the_product_of_the_matrices(frame, rng):
    M, values, matrix = random_mueller(rng, frame)
    a, b = rng.uniform(0, 2 * np.pi, (2, 50))
    d = M.signal(T, P, xi)
    np.testing.assert_allclose(signal_value(d, a, b, {**values, "xi": 0.37}), tod(matrix, a, b, 0.37, frame), atol=1e-13)
    assert {n for n, _ in d.couples} == {0, 2}


def test_components():
    """The five components for elements that do not depend on φ."""
    m = {x: Coeff("m_" + x, real=True) for x in NAMES}
    d = Mueller(**m).signal(T, P, xi)
    a = (m["QQ"] + m["UU"]) / 2 + 1j * (m["UQ"] - m["QU"]) / 2
    b = (m["QQ"] - m["UU"]) / 2 + 1j * (m["UQ"] + m["QU"]) / 2
    assert d == SignalModel({
        (0, 0): m["II"] * T + m["I"],
        (2, 4): phase(2, xi) * conj(b) * P / 2,
        (2, 0): phase(-2, xi) * a * P / 2,
        (0, 2): phase(2, xi) * ((m["QI"] - 1j * m["UI"]) * T + m["Q"] - 1j * m["U"]) / 2,
        (2, 2): (m["IQ"] - 1j * m["IU"]) * P / 2,
    })


@pytest.mark.parametrize("frame", ["hwp", "telescope"])
def test_ideal_plate_and_no_plate(frame):
    assert Mueller(frame=frame).signal(T, P) == ideal
    assert Mueller(frame=frame).signal(T, P, xi) == T + Re(P * cis(-(2 * psi + 4 * phi - 2 * xi)))
    nothing = Mueller(QQ=1, UU=1, QU=0, UQ=0, frame=frame)
    assert nothing.signal(T, P, xi) == T + Re(P * cis(-2 * (psi + xi)))


def test_leak_at_4f():
    """M_QI and M_UI at 4f in telescope coordinates are at 2f in HWP coordinates. Both leak T into (0, 4)."""
    want = ideal + eps * T * cos(4 * phi + q)
    assert Mueller(QI=eps * cos(2 * phi + q), UI=eps * sin(2 * phi + q)).signal(T, P) == want
    assert Mueller(QI=eps * cos(4 * phi + q), UI=eps * sin(4 * phi + q), frame="telescope").signal(T, P) == want


def test_cos_and_sin():
    assert cos(2 * phi + q) == Re(cis(2 * phi + q))
    assert sin(2 * phi + q) == cos(2 * phi + q - pi / 2)
    assert cos(2 * phi) * cos(2 * phi) + sin(2 * phi) * sin(2 * phi) == 1


def test_errors():
    with pytest.raises(ValueError, match="frame"):
        Mueller(frame="sky")
    for bad, words in ((psi, "phi"), ("0.1", "phi")):
        with pytest.raises(TypeError, match=words):
            Mueller(QI=bad)
    for bad, words in ((cos(2 * psi), "orientation psi"), (Coeff("c"), "must be real"), (cis(2 * phi), "must be real"),
                       (T, "only contain phi"), (Coeff("b", real=True, ell=True), "only contain phi"),
                       (Orientation("h")(0, 4), "only contain phi")):
        with pytest.raises(ValueError, match=words):
            Mueller(QI=bad)
    with pytest.raises(ValueError, match="must be real"):
        Mueller().signal(T, P, Coeff("c"))
    with pytest.raises(TypeError, match="cos"):
        cos(q)
    with pytest.raises(ValueError, match="fast_hwp"):
        map_make([(Orientation("h", det=1, fast_hwp=True), ideal), (Orientation("h", det=2), ideal)], Basis.iqu(True))


# ---------------------------------------------------------------- maps

# name: ((number of the scan, polarization angle ξ) for each detector, components to solve for)
CASES = {
    "one": ([(None, 0)], Basis.iqu(hwp=True)),
    "one, 30 degrees": ([(None, pi / 6)], Basis.iqu(hwp=True)),
    "one, QU": ([(None, 0)], Basis.qu(hwp=True)),
    "one, (0, 4)": ([(None, 0)], Basis.iqu(hwp=True).extend([(0, 4)])),
    "pair": ([(None, 0), (None, pi / 2)], Basis.iqu(hwp=True)),
    "45 degrees": ([(None, 0), (None, pi / 4)], Basis.iqu(hwp=True)),
    "two scans": ([(1, 0), (2, pi / 3)], Basis.iqu(hwp=True)),
}


@pytest.mark.filterwarnings("ignore:this Basis does not solve for T")
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_maps_are_the_least_squares_solution(case, fast, rng):
    """With `fast`, every ψ is seen at 16 equally spaced φ. Then h with m ≠ 0 is exactly 0, and the limit is exact."""
    dets, basis = CASES[case]
    M, values, matrix = random_mueller(rng, "hwp")
    samples, maps, hits = {}, {}, {}
    for det in dict.fromkeys(det for det, _ in dets):
        a, b = rng.uniform(0, 2 * np.pi, (2, 40 + 7 * (det or 0)))
        if fast:
            a = np.repeat(a[: 5 + (det or 0)], 16)
            b = 2 * np.pi * np.arange(a.size) / 16
        samples[det], hits[det] = (a, b), np.array([a.size])
        maps |= {Orientation("h", det=det)(n, m).name: np.array([np.exp(1j * (n * a + m * b)).mean()])
                 for n in range(5) for m in ((0,) if fast else range(-12, 13)) if (n, m) > (0, 0)}

    rows, right = [], []
    for det, angle in dets:
        a, b = samples[det]
        angle = float(angle)
        right.append(tod(matrix, a, b, angle, "hwp"))
        for n, m in basis.couples:
            t = n * (a - angle) + m * b                       # measured from the detector's own polarization axis
            rows.append([np.cos(t), np.sin(t)] if (n, m) != (0, 0) else [np.cos(t)])
    width = len(basis.couples)
    A = np.concatenate([np.array([c for x in rows[i:i + width] for c in x]).T for i in range(0, len(rows), width)])
    x = np.linalg.lstsq(A, np.concatenate(right), rcond=None)[0]
    want, at = {}, 0
    for c in basis.couples:
        want[c] = x[at] if c == (0, 0) else x[at] + 1j * x[at + 1]
        at += 1 if c == (0, 0) else 2

    h = {det: Orientation("h", det=det, fast_hwp=fast) for det in samples}
    m = map_make([(h[det].rotate(-angle), M.signal(T, P, angle).rotate(-angle)) for det, angle in dets], basis)
    K = m.kernels(maps, hits, values)
    for c in basis.couples:
        np.testing.assert_allclose(value(m.component(*c), values, K), want[c], atol=1e-11)


def test_ideal_detectors_give_back_the_sky():
    for fast in (False, True):
        h = Orientation("h", fast_hwp=fast)
        m = map_make([(h.rotate(-x), Mueller().signal(T, P, x).rotate(-x)) for x in (0, xi, pi / 2)], Basis.iqu(True))
        assert m.T == T and m.P == P


# ---------------------------------------------------------------- the limit of a fast HWP


def test_fast_rotation_by_hand():
    h = Orientation("h", fast_hwp=True)
    assert h(2, 4) == 0 and h(2) == Orientation("h")(2) and h(0) == 1
    assert h.rotate(pi / 2)(0, 4) == 0
    leak = Mueller(QI=eps * cos(2 * phi + q), UI=eps * sin(2 * phi + q)).signal(T, P)
    m = map_make((h, leak), Basis.iqu(hwp=True))
    assert m.T == T
    assert m.P == P + eps * phase(-1, q) * h(2) * T == 2 * leak.project(h, 2, 4)
    assert m.definitions() == []
    assert power_spectrum(m.P).latex() == power_spectrum(P + eps * phase(-1, q) * Orientation("h")(2) * T).latex()
    # solving for (0, 4) removes the leakage. For elements that do not depend on φ, it is proportional to h with m ≠ 0
    assert map_make((h, leak), Basis.iqu(hwp=True).extend([(0, 4)])).P == P
    assert map_make((h, Mueller(QI=eps, IQ=eps, QQ=1 - eps, UU=eps - 1).signal(T, P)), Basis.iqu(True)).P == (1 - eps) * P
    # for an offset fixed in the focal plane, only the leakage from T is dropped
    rho = Coeff("rho", real=True)
    moved = map_make((h, ideal.displace(rho, psi)), Basis.iqu(hwp=True))
    assert moved.P == P - rho / 2 * (h(1) * eth_bar(P) + h(-1) * eth(P))
    assert moved.T == T - rho / 2 * (h(1) * eth_bar(T) + h(-1) * eth(T))


def test_fast_rotation_of_two_scans():
    """If the detectors scan separately, the hit fractions enter, and the result is written with K."""
    leak = Mueller(QI=eps * cos(2 * phi), UI=eps * sin(2 * phi)).signal(T, P)
    m = map_make([(Orientation("h", det=i, fast_hwp=True), leak) for i in (1, 2)], Basis.iqu(hwp=True))
    total, *rest = m.definitions(m.P)
    assert "tot" in total
    assert rest == [rf"K^{{({i})}}_{{(2,4),(0,4)}} = w^{{({i})}}\, {{}}_{{2,0}}\tilde{{h}}^{{({i})}}" for i in (1, 2)]
    g = Coeff("g", real=True)
    m = map_make([(Orientation("h", det=i, fast_hwp=True), (1 + (i - 1) * g) * ideal) for i in (1, 2)], Basis.iqu(True))
    assert m.definitions(m.P)[1:] == ["K^{(1)}_{(2,4),(2,4)} = w^{(1)}"]      # the average gain. T does not leak


def test_pixels_without_hits_in_the_fast_limit():
    h = Orientation("h", fast_hwp=True)
    m = map_make((h, ideal + eps * T * cos(4 * phi)), Basis.iqu(hwp=True))
    out = m.kernels({"h(2,0)": np.array([0.3, 0, np.nan, 0.1j])}, np.array([5, 0, 5, 2]))
    np.testing.assert_array_equal(out["h(2,0)"], [0.3, np.nan, np.nan, 0.1j])
