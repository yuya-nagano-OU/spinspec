"""The fast sums over ℓ1 and ℓ2, and values from HEALPix maps (`evaluate_maps`)."""

import numpy as np
import pytest

from spinspec import Basis, Coeff, Mask, Orientation, Scan, Sky, SkyStats, eb_spectra, map_make, power_spectrum
from spinspec.map_making import scan_value
from spinspec.numeric import CouplingSum, Harmonics, Maps, _gauss_legendre, _wigner_d, sYlm, three_j_sum
from test_compact import VALUES, P, T, by_hand, ideal, random_scan, synchronous
from test_mask import FULL, pair, uniform
from test_numeric import LMAX

h, W, V = Orientation("h"), Mask("W"), Mask("V")


# ---------------------------------------------------------------- sums over ℓ1 and ℓ2


@pytest.mark.parametrize("scan, sky", [
    ((0, 0), (-2, -2)), ((2, 2), (0, 0)), ((-1, 3), (3, -1)), ((0, -4), (2, 2)), ((-5, 0), (3, 1)),  # s + t even
    ((1, 0), (0, 0)), ((1, 2), (1, -3)), ((0, 3), (0, -2)),                                           # odd
])
def test_fast_sum_equals_the_three_j_sum(scan, sky, rng):
    A, B = rng.normal(size=9) + 1j * rng.normal(size=9), rng.normal(size=11)
    want = three_j_sum(A, B, scan, sky, 7)
    assert np.abs(want).max() > 1e-2
    fast = CouplingSum(8, 10, 7)
    np.testing.assert_allclose(fast(A, B, scan, sky), want, atol=1e-14)
    np.testing.assert_allclose(fast.matrix(A, scan, sky) @ B, want, atol=1e-14)


def test_wigner_d_at_high_ell():
    """Errors of the recurrence do not grow with ℓ: the d^ℓ are orthogonal in x."""
    x, w = _gauss_legendre(1001)
    for a, b in ((0, 0), (2, 2), (2, -2), (4, -6)):
        d = dict(_wigner_d(a, b, x, 1000))
        for l in (10, 300, 1000):
            assert (w * d[l] ** 2).sum() * (2 * l + 1) / 2 == pytest.approx(1, abs=1e-12)
            assert (w * d[l] * d[l - 2]).sum() == pytest.approx(0, abs=1e-14)


def test_gauss_legendre():
    for n in (1, 2, 5, 40):
        want = np.polynomial.legendre.leggauss(n)
        for a, b in zip(_gauss_legendre(n), want):
            np.testing.assert_allclose(a[::-1], b, atol=1e-14)


def test_method_3j(random_alm, sky):
    """The two methods of `evaluate`. Other tests compare the default, fast one with direct integration."""
    U, g = Scan("U", 1), Coeff("g")
    s = power_spectrum(U * T + g * h(3) * h(2).conj() * T, U * T + h(3) * P.conj())
    scan = {"U": random_alm(1), "h(2,0)": random_alm(2, 3), "h(3,0)": random_alm(3, 3), "h(1,0)": random_alm(1)}
    fast, slow = (s.evaluate(3, {"g": 0.3 - 0.2j}, sky, scan, method=k) for k in ("fast", "3j"))
    assert np.abs(slow).max() > 1e-3
    np.testing.assert_allclose(fast, slow, atol=1e-13)
    # with a short sky C_ℓ, the scan field is needed only up to ℓ1 = lmax + ℓ2
    short = {k: x[:3] for k, x in sky.items()}
    s = power_spectrum(U * T + h(-1) * P)
    fast, slow = (s.evaluate(2, {}, short, scan, method=k) for k in ("fast", "3j"))
    np.testing.assert_allclose(fast, slow, atol=1e-13)
    with pytest.raises(ValueError, match="3j"):
        s.evaluate(3, {"g": 0.3}, sky, scan, method="exact")


# ---------------------------------------------------------------- from maps


hp = pytest.importorskip("healpy")
NSIDE = 16


def on_pixels(alm, atoms):
    """Values in the pixels from h_lm. The spherical harmonics are made without healpy."""
    theta, ph = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    return {a.name: sum(alm[a.name][l, LMAX + m] * sYlm(a.spin, l, m, theta, ph)
                        for l in range(abs(a.spin), LMAX + 1) for m in range(-l, l + 1)) + 0 * theta for a in atoms}


@pytest.mark.parametrize("case, masks", [(pair, (W, V)), (uniform, (W, W)), (synchronous, (1, 1)), (by_hand, (1, 1))])
def test_maps_and_coefficients_give_the_same_value(case, masks, sphere, random_alm, rng, sky):
    """Includes complex spin-0 fields, negative spins, products of scan fields, full-sky means, and terms without the sky."""
    pol, temp = case()
    sky = {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}
    cl = eb_spectra(masks[0] * pol, masks[1] * temp, FULL)
    exprs = cl["TE"].source.first
    alm, *_ = random_scan(exprs, sphere, random_alm)
    maps = on_pixels(alm, {f.atom for x in exprs for scan, *_ in x.terms for f in scan})
    coeffs = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}
    for name, s in cl.items():
        want = s.evaluate(4, coeffs, sky, alm)
        got = s.evaluate_maps(4, coeffs, sky, maps, lmax_scan=20, iterations=8)
        assert np.abs(want).max() > 1e-4, name
        np.testing.assert_allclose(got, want, atol=1e-8 * np.abs(want).max(), err_msg=name)


def test_products_of_scan_fields(random_alm, rng):
    """C_ℓ^{AB} for every pair of fields: all signs of the spin and all combinations of complex conjugates."""
    A, B, C = Scan("A", 0), Scan("B", 1), Scan("C", -2)
    atoms = [f.atom for x in (A, B, C, W) for (scan, *_) in x.terms for f in scan]
    alm = {a.name: random_alm(a.spin) for a in atoms}
    real = np.zeros_like(alm["W"])
    real[:, LMAX] = rng.normal(size=LMAX + 1)  # a real field with only m = 0
    alm["W"] = real
    a, b = Harmonics(alm), Maps(on_pixels(alm, atoms), lmax_scan=20, iterations=8)
    scans = [next(iter(x.terms))[0] for x in (A, A.conj(), B, B.conj(), C, C.conj(), W, W * B, A * C)]
    for p in scans:
        for q in scans:
            x, y = a.cl(p, q), b.cl(p, q)
            n = min(len(x), 11)
            np.testing.assert_allclose(y[:n], x[:n], atol=1e-8, err_msg=f"{p} {q}")
        assert b.mean(p) == pytest.approx(a.mean(p), abs=1e-8)


# ---------------------------------------------------------------- unobserved pixels


@pytest.fixture()
def partial(rng):
    """A scan with some pixels unobserved. (result of map_make, maps, unobserved pixels, sky)"""
    g1, g2 = (Coeff("g", real=True, det=i) for i in (1, 2))
    m = map_make([(h, (1 + g1) * ideal), (h.rotate(np.pi / 2), (1 + g2) * ideal)], Basis.iqu())
    npix = hp.nside2npix(NSIDE)
    angle = rng.uniform(0, 2 * np.pi, (npix, 12))
    empty = np.arange(npix) < 500
    H = {h(n).name: np.where(empty, 0, np.exp(1j * n * angle).mean(1)) for n in (2, 4)}
    K = m.kernels(H, hits=np.where(empty, 0, 12))
    assert all(np.isnan(x[empty]).all() and np.isfinite(x[~empty]).all() for x in K.values())
    sky = {k: 1 / (1.0 + np.arange(20)) for k in ("TT", "EE", "BB", "TE")}
    return m, K, empty, sky, {"g[1]": 0.1, "g[2]": -0.2}


def test_pixels_with_zero_weight_need_no_value(partial):
    m, K, empty, sky, coeffs = partial
    w = np.where(np.arange(empty.size) < 700, 0, 0.7)
    cl = eb_spectra(W * m.P, W * m.T)
    filled = {k: np.where(empty, 123.0, x) for k, x in K.items()}  # where the weight is 0, any value gives the same result
    for s in cl.values():
        got = s.evaluate_maps(10, coeffs, sky, {"W": w, **K})
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got, s.evaluate_maps(10, coeffs, sky, {"W": w, **filled}))


def test_scan_value_with_zero_weight(partial):
    """The maps of F and G in the short form are 0 as well where the weight is 0."""
    m, K, empty, *_ = partial
    a, U = Coeff("a"), Scan("U", 2)
    w = np.where(empty, 0, 0.7)
    s = eb_spectra(W * (a * h(2) + U) * T)["BB"].compact()
    x, = s.fields.values()
    values = scan_value(x, {"W": w, "h(2,0)": np.where(empty, np.nan, 1), "U": np.where(empty, np.inf, 1j)}, {"a": 2})
    np.testing.assert_allclose(values, w * (2 + 1j))


def test_errors(partial):
    m, K, empty, sky, coeffs = partial
    masked = eb_spectra(W * m.P)["BB"]
    with pytest.raises(ValueError, match="in 500 pixels.*Mask"):
        eb_spectra(m.P)["BB"].evaluate_maps(10, coeffs, sky, K)
    with pytest.raises(ValueError, match="in 400 pixels.*Mask"):  # the weight is not 0 in some unobserved pixels
        masked.evaluate_maps(10, coeffs, sky, {"W": (np.arange(empty.size) >= 100) * 1.0, **K})
    with pytest.raises(KeyError, match="W"):
        masked.evaluate_maps(10, coeffs, sky, K)
    with pytest.raises(ValueError, match="up to ell = 10"):
        A = Coeff("A", real=True)
        eb_spectra(P + A * h(2))["BB"].evaluate_maps(10, {"A": 1}, sky, {"h(2,0)": np.ones(empty.size)}, lmax_scan=8)
