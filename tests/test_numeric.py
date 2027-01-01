"""Values of the derived formulas against direct integration over the sphere (without the formulas or 3j symbols)."""

import numpy as np
import pytest
from sympy.physics.wigner import wigner_3j

from direct import direct_cl, ylm_table
from spinspec import Coeff, Orientation, Scan, Sky, SkyStats, conj, eb_spectra, power_spectrum
from spinspec.numeric import conjugate_alm, sYlm, wigner3j

LMAX = 5
T, P = Sky("T", 0, real=True), Sky("P", 2)
g, h = Coeff("g"), Orientation("h")
RESPONSE = {"T": (0, {"T": 1}), "P": (2, {"E": -1, "B": -1j}), "P*": (-2, {"E": -1, "B": 1j})}


def close(a, b):
    assert np.abs(b).max() > 1e-3  # not just a comparison of zeros
    np.testing.assert_allclose(a, b, atol=1e-12 * np.abs(b).max(), rtol=0)


def terms(*items):
    return [(c, H, *RESPONSE[s]) for c, H, s in items]


@pytest.fixture()
def scans(sphere, random_alm):
    """Coefficients of h2 and h4, and their values on the grid."""
    alm = {n: random_alm(n) for n in (2, 4)}
    H = {n: sphere.field(a, n) for n, a in alm.items()}
    H.update({-n: H[n].conj() for n in (2, 4)})
    H[0] = np.ones_like(H[2])
    return {h(n).name: a for n, a in alm.items()}, H


def test_wigner3j():
    for a in [(2, 3, 4, 1, -2, 1), (5, 5, 5, -4, 2, 2), (2, 2, 0, 1, -1, 0), (1, 3, 2, 0, 0, 0), (4, 5, 9, 4, -5, 1)]:
        assert wigner3j(*a) == pytest.approx(float(wigner_3j(*a)), abs=1e-14)


def test_harmonics_agree_and_are_standard(sphere):
    th, ph = sphere.theta, sphere.phi
    for s in range(-4, 5):
        for (l, m), y in ylm_table(s, 5, th, ph).items():
            np.testing.assert_allclose(sYlm(s, l, m, th, ph), y, atol=1e-12)
            np.testing.assert_allclose(y.conj(), (-1) ** (s + m) * sYlm(-s, l, -m, th, ph), atol=1e-12)
    # 0Y is the usual Y_lm, and ð = -(∂θ + i ∂φ/sinθ) gives √(l(l+1)) times 1Y
    np.testing.assert_allclose(sYlm(0, 1, 1, th, ph), -np.sqrt(3 / 8 / np.pi) * np.sin(th) * np.exp(1j * ph))
    e = 1e-5
    for l, m in ((3, 2), (4, -1)):
        d = (sYlm(0, l, m, th + e, ph) - sYlm(0, l, m, th - e, ph)) / (2 * e)
        eth = -(d + 1j * (1j * m) * sYlm(0, l, m, th, ph) / np.sin(th))
        np.testing.assert_allclose(eth, np.sqrt(l * (l + 1)) * sYlm(1, l, m, th, ph), atol=1e-7)


def test_conjugate_alm(sphere, random_alm):
    for s in (1, 2):
        a = random_alm(s)
        np.testing.assert_allclose(sphere.field(conjugate_alm(a, s), -s), sphere.field(a, s).conj(), atol=1e-12)


def test_A(sphere, scans, sky):
    alm, H = scans
    c = 0.3 + 0.2j
    model = P + g * h(2) * T
    X = terms((1, H[0], "P"), (c, H[2], "T"))
    Xc = terms((1, H[0], "P*"), (np.conj(c), H[-2], "T"))
    for y, Y, t in ((None, X, 2), (model.conj(), Xc, -2)):
        want = direct_cl(sphere, X, Y, (2, t), LMAX, sky, LMAX)
        close(power_spectrum(model, y).evaluate(LMAX, {"g": c}, sky, alm), want)


def test_B(sphere, scans, sky):
    alm, H = scans
    model = P + 2 * h(2) * T + h(4) * conj(P)
    X = terms((1, H[0], "P"), (2, H[2], "T"), (1, H[4], "P*"))
    Xc = terms((1, H[0], "P*"), (2, H[-2], "T"), (1, H[-4], "P"))
    pp = direct_cl(sphere, X, X, (2, 2), LMAX, sky, LMAX)
    pc = direct_cl(sphere, X, Xc, (2, -2), LMAX, sky, LMAX)
    close(power_spectrum(model).evaluate(LMAX, {}, sky, alm), pp)
    close(power_spectrum(model, model.conj()).evaluate(LMAX, {}, sky, alm), pc)
    # Ê = -(X + X̄)/2 and B̂ = i(X - X̄)/2, so four directly integrated spectra fix EE, BB and EB
    cp = direct_cl(sphere, Xc, X, (-2, 2), LMAX, sky, LMAX)
    cc = direct_cl(sphere, Xc, Xc, (-2, -2), LMAX, sky, LMAX)
    out = eb_spectra(model)
    close(out["EE"].evaluate(LMAX, {}, sky, alm), (pp + pc + cp + cc) / 4)
    close(out["BB"].evaluate(LMAX, {}, sky, alm), (pp - pc - cp + cc) / 4)
    close(out["EB"].evaluate(LMAX, {}, sky, alm), 1j * (pp - pc + cp - cc) / 4)
    # a formula derived without this correlation refuses a nonzero TB
    with pytest.raises(ValueError, match="without this correlation"):
        out["EE"].evaluate(LMAX, {}, {**sky, "TB": sky["TT"]}, alm)


def test_everything_correlated_and_odd_spins(sphere, random_alm, rng, sky):
    """Odd spins, a spin-0 scan field with nonzero mean, an ℓ-dependent coefficient, TB and EB."""
    sky = {**sky, "TB": rng.uniform(-0.4, 0.4, LMAX + 1), "EB": rng.uniform(-0.4, 0.4, LMAX + 1)}
    stats = SkyStats(nonzero=["TB", "EB"])
    U, V, W = Scan("U", 1), Scan("V", 0), Scan("W", -1)
    b = Coeff("b", ell=True)
    alm = {"U": random_alm(1), "V": random_alm(0), "W": random_alm(-1)}
    F = {k: sphere.field(a, s) for (k, a), s in zip(alm.items(), (1, 0, -1))}
    bl = rng.normal(size=LMAX + 1) + 1j * rng.normal(size=LMAX + 1)
    one = np.ones_like(F["U"])

    x = g * U * (b * T) + W * P                       # spin 1
    X = [(0.4 - 1j, F["U"], 0, {"T": bl}), *terms((1, F["W"], "P"))]
    y = P + V * P + U * U * (b * T)                   # spin 2
    Y = [*terms((1, one, "P"), (1, F["V"], "P")), (1, F["U"] ** 2, 0, {"T": bl})]
    z = conj(U) * P + g * U * T                       # spin 1, with a conjugate scan field
    Z = terms((1, F["U"].conj(), "P"), (0.4 - 1j, F["U"], "T"))
    w = conj(U) * conj(U) * P                         # spin 0
    W2 = terms((1, F["U"].conj() ** 2, "P"))
    values = {"g": 0.4 - 1j, "b": bl}
    x, y, z, w = (x, X, 1), (y, Y, 2), (z, Z, 1), (w, W2, 0)
    for (p, A, s), (q, B, t) in ((x, x), (x, y), (y, y), (z, z), (z, w), (w, x)):
        want = direct_cl(sphere, A, B, (s, t), LMAX, sky, LMAX)
        close(power_spectrum(p, q, stats).evaluate(LMAX, values, sky, alm), want)


def test_sky_convention_is_that_of_healpy():
    hp = pytest.importorskip("healpy")
    rng = np.random.default_rng(3)
    L, nside = 3, 8
    E, B = (rng.normal(size=10) + 1j * rng.normal(size=10) for _ in range(2))
    for a in (E, B):
        a[: L + 1] = a[: L + 1].real
        a[hp.Alm.getlm(L)[0] < 2] = 0
    q, u = hp.alm2map_spin([E, B], nside, 2, L)
    th, ph = hp.pix2ang(nside, np.arange(12 * nside**2))
    total = 0
    for l in range(2, L + 1):
        for m in range(-l, l + 1):
            e, b = (a[hp.Alm.getidx(L, l, abs(m))] for a in (E, B))
            if m < 0:
                e, b = (-1) ** m * np.conj(e), (-1) ** m * np.conj(b)
            total = total - (e + 1j * b) * sYlm(2, l, m, th, ph)
    np.testing.assert_allclose(total, q + 1j * u, atol=1e-10)


@pytest.mark.parametrize("spin", [1, 2, 3])
def test_response_of_conjugate_sky_fields(sphere, random_alm, spin):
    """The complex conjugate of S = Σ -(E+iB)_lm sY_lm can be written with -sY and `response`."""
    G = Sky("G", spin)
    # coefficients of real fields E, B: X_{l,-m} = (-1)^m X_lm*
    E, B = (a + conjugate_alm(a, 0) for a in (random_alm(spin), random_alm(spin)))
    alm = {"E_G": E, "B_G": B}
    values = []
    for x in (G, G.conj()):
        (_, sky, _), = x.terms
        coeffs = sum(complex(r) * alm[c] for c, r in sky.response.items())
        values.append(sphere.field(coeffs, sky.spin))
    close(values[1], values[0].conj())
