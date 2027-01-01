"""Comparison with results of SBM itself (0.5 or later). Skipped if SBM is not installed.

    pip install git+https://github.com/yusuke-takase/SBM.git      (sbm on PyPI is an unrelated package)

From the same sky a_ℓm and the same scan, SBM makes maps and spinspec evaluates the derived formulas.
The maps of the sky and its derivatives are also made separately: by healpy for SBM, and from spherical harmonics here.
"""

import numpy as np
import pytest

from spinspec import (Basis, Coeff, Mueller, Orientation, Re, Sky, cis, cos, eb_spectra, map_make, phi, pi,
                      power_spectrum, psi, sin)
from spinspec.map_making import scan_value
from spinspec.numeric import sYlm
from test_eth import number, response
from test_numeric import LMAX

sbm = pytest.importorskip("sbm")
if not hasattr(sbm, "map_make"):
    pytest.skip("this sbm is an unrelated package with the same name", allow_module_level=True)
hp = pytest.importorskip("healpy")
sy = sbm.systematics

NSIDE = 8
COUPLES = [(n, m) for n in range(7) for m in (-8, -4, 0, 4, 8)]
WEDGE = [(n, m) for n in range(7) for m in range(-10, 11)]
T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
g = {i: Coeff("g", real=True, det=i) for i in (1, 2)}
rho = {i: Coeff("rho", real=True, det=i) for i in (1, 2)}
chi = {i: Coeff("chi", real=True, det=i) for i in (1, 2)}
delta = Coeff("Delta", real=True)
VALUES = {"g[1]": 0.02, "g[2]": -0.03, "rho[1]": 0.05, "rho[2]": 0.08, "chi[1]": 0.7, "chi[2]": -1.9, "Delta": 0.04}
g1, g2, r1, r2, c1, c2, D = VALUES.values()
ideal, with_hwp = T + Re(P * cis(-2 * psi)), T + Re(P * cis(-(2 * psi + 4 * phi)))


def offset(sky, r, c):
    """The offset of one detector without an HWP (abs_pointing of SBM is for an HWP, so the components are written by hand)."""
    u = r * np.exp(-1j * c)
    return sbm.SignalModel({(1, 0): -u / 2 * sky.eth_i - np.conj(u) / 4 * sky.eth_bar_p, (3, 0): -u / 4 * sky.eth_p})


# ---------------------------------------------------------------- the same model written in both
# Each gives (data of SBM, Basis of SBM, result of spinspec). H has the maps of h of SBM [first, second]


def pair_difference(sky, H, second=False):
    """The difference of an orthogonal pair, with gain mismatch and separate pointing offsets."""
    model = (sy.sky_signal(sky, pair_difference=True) + sy.diff_gain(sky, g1, g2)
             + sy.diff_pointing(sky, r1, c1, r2, c2, second_order=second))
    d = [x.displace(rho[i], psi + chi[i], 1 + second) + g[i] * x
         for i, x in ((1, ideal), (2, T + Re(P * cis(-2 * (psi + pi / 2)))))]
    return (H[0], model), sbm.Basis.qu(False), map_make((h, (d[0] - d[1]) / 2), Basis.qu())


def pair_difference_2(sky, H):
    return pair_difference(sky, H, True)


def pointing_hwp(sky, H, second=False, templates=()):
    """One detector with an HWP, and an offset fixed in the focal plane."""
    model = sy.sky_signal(sky, hwp=True) + sy.abs_pointing(sky, r1, c1, second_order=second)
    m = map_make((h, with_hwp.displace(rho[1], psi + chi[1], 1 + second)), Basis.iqu(hwp=True).extend(templates))
    return (H[0], model), sbm.Basis.iqu(True).extend(templates), m


def pointing_hwp_2(sky, H):
    return pointing_hwp(sky, H, True)


def pointing_hwp_templates(sky, H):
    return pointing_hwp(sky, H, True, sy.abs_pointing.templates[:1])


def wedge(sky, H, second=False):
    """An offset that rotates with the HWP."""
    model = sy.sky_signal(sky, hwp=True) + sy.hwp_wedge(sky, r1, c1, second_order=second)
    m = map_make((h, with_hwp.displace(rho[1], psi + phi + chi[1], 1 + second)), Basis.iqu(hwp=True))
    return (H[0], model), sbm.Basis.iqu(True), m


def wedge_2(sky, H):
    return wedge(sky, H, True)


def two_scans(sky, H, templates=()):
    """Two detectors that scan separately, with different hits, gains, offsets and polarization angle errors."""
    s = sy.sky_signal(sky)
    data = [(H[0], (1 + g1) * s + offset(sky, r1, c1)), (H[1], (1 + g2) * s + sy.polarization_angle(sky, D))]
    ours = [(Orientation("h", det=1), g[1] * ideal + ideal.displace(rho[1], psi + chi[1])),
            (Orientation("h", det=2), g[2] * ideal + T + Re(P * cis(-2 * (psi + delta))))]
    return data, sbm.Basis.iqu(False).extend(templates), map_make(ours, Basis.iqu().extend(templates))


def solved_pair(sky, H, parts=2):
    """An orthogonal pair solved together, without differencing. The second signal is written along its own polarization axis."""
    s = sy.sky_signal(sky)
    data = [(H[0], (1 + g1) * s + offset(sky, r1, c1)), (H[0].rotate(np.pi / parts), (1 + g2) * s + offset(sky, r2, c2))]
    ours = [(h, g[1] * ideal + ideal.displace(rho[1], psi + chi[1])),
            (h.rotate(pi / parts), g[2] * ideal + ideal.displace(rho[2], psi + chi[2]))]
    return data, sbm.Basis.iqu(False), map_make(ours, Basis.iqu())


def solved_45_degrees(sky, H):
    """Two detectors on the same focal plane, with polarization axes 45° apart."""
    return solved_pair(sky, H, 4)


# Elements in HWP coordinates: (constant part, amplitude at 2f, phase at 2f)
PLATE = {"II": (0.98, 0.02, 0.4), "IQ": (0.03, 0.01, -0.8), "IU": (-0.02, 0.04, 1.9), "QI": (0.05, 0.06, 0.3),
         "QQ": (0.93, 0.05, 2.2), "QU": (0.04, 0.03, -1.1), "UI": (-0.03, 0.07, 1.2), "UQ": (0.06, 0.02, 0.9),
         "UU": (-0.9, 0.04, -2.5)}


def plate():
    """(Mueller of spinspec, {k: M_k} for hwp_mueller of SBM)."""
    m0, m2 = np.eye(4), np.zeros((4, 4), complex)
    for x, (a, amp, angle) in PLATE.items():
        at = "IQU".index(x[0]), "IQU".index(x[1])
        m0[at], m2[at] = a, amp / 2 * np.exp(1j * angle)
    return Mueller(**{x: a + amp * cos(2 * phi + angle) for x, (a, amp, angle) in PLATE.items()}), {0: m0, 2: m2}


def non_ideal_hwp(sky, H):
    """An HWP with a non-ideal Mueller matrix that also varies at 2f."""
    M, harmonics = plate()
    model = sy.sky_signal(sky, hwp=True) + sy.hwp_mueller(sky, harmonics)
    return (H[0], model), sbm.Basis.iqu(True), map_make((h, M.signal(T, P)), Basis.iqu(hwp=True))


def synchronous(sky, H):
    """A sky-independent HWP synchronous signal and leakage of T. The detector has a polarization angle."""
    plain, polarized, leak = {0: 0.4, 2: 0.3 * np.exp(0.5j)}, {2: 0.25 * np.exp(0.9j), 4: 0.7 * np.exp(-1.1j)}, (0.06, 0.3)
    model = (sy.sky_signal(sky, hwp=True, pol_angle_rad=0.37) + sy.hwp_ip(sky, leak[0], leak[1] - 2 * 0.37)
             + sy.hwp_synchronous_signal(sky.npix, plain, polarized, pol_angle_rad=0.37))
    wave = lambda D, f: sum(float(abs(a)) * (f(k * phi + float(np.angle(a))) if k else 1) for k, a in D.items())
    M = Mueller(QI=leak[0] * cos(4 * phi + leak[1]), UI=leak[0] * sin(4 * phi + leak[1]),
                I=wave(plain, cos), Q=wave(polarized, cos), U=wave(polarized, sin), frame="telescope")
    return (H[0], model), sbm.Basis.iqu(True), map_make((h, M.signal(T, P, 0.37)), Basis.iqu(hwp=True))


def solved_with_n1(sky, H):
    """Solving for (1, 0) together with T, Q, U."""
    return two_scans(sky, H, [(1, 0)])


def ideal_hwp(sky, H):
    return (H[0], sy.sky_signal(sky, hwp=True)), sbm.Basis.iqu(True), map_make((h, with_hwp), Basis.iqu(hwp=True))


# HWP angle errors [rad], {k: amplitude e^{i phase}}
ANGLE_ERROR = {1: 0.011 * np.exp(0.4j), 2: 0.02 * np.exp(0.7j), 4: 0.013 * np.exp(-1.3j)}


def with_angle_error(case, size):
    """The case of a true HWP angle φ + size × ANGLE_ERROR. SBM does not expand it, and spinspec is of first order."""
    def shifted(sky, H):
        (scan, model), basis, m = case(sky, H)
        delta = sum(size * float(abs(a)) * cos(k * phi + float(np.angle(a))) for k, a in ANGLE_ERROR.items())
        model = model + sy.hwp_angle_error(model, {k: size * a for k, a in ANGLE_ERROR.items()})
        return (scan, model), basis, map_make((h, m.signals[0].shift_hwp(delta)), m.basis)
    return shifted


CASES = [pair_difference, pair_difference_2, pointing_hwp, pointing_hwp_2, pointing_hwp_templates, wedge, wedge_2,
         non_ideal_hwp, synchronous, two_scans, solved_pair, solved_45_degrees, solved_with_n1]


# ---------------------------------------------------------------- values


def scans(rng, npix, most=14, couples=WEDGE):
    """Two scans with random orientations, with hits that differ from pixel to pixel."""
    out = []
    for _ in range(2):
        pixels = np.repeat(np.arange(npix), rng.integers(8, most + 1, npix))
        a, b = rng.uniform(0, 2 * np.pi, (2, pixels.size))
        out.append(sbm.HMaps.from_samples(hp.npix2nside(npix), pixels, a, b, couples))
    return out


def our_h(H, m):
    """Pass the maps of h from SBM under the names of spinspec."""
    maps, hits = {}, {}
    for x, det in zip(H, dict.fromkeys(d.det for d in m.system.detectors)):
        hits[det] = x.hits
        name = "h" if det is None else f"h[{det}]"
        maps |= {f"{name}({n},{k})": x.h(n, k) for n, k in x.couples}
    return maps, hits


class SkyMaps:
    """Maps of the sky fields (also with ð), from the a_ℓm of healpy (m ≥ 0) and formulas of the spherical harmonics."""

    def __init__(self, alm, nside):
        self.alm, self.lmax, self.maps = alm, hp.Alm.getlmax(alm.shape[1]), {}
        self.angles = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))

    def coefficient(self, x, l, m):
        a = self.alm["TEB".index(x), hp.Alm.getidx(self.lmax, l, abs(m))]
        return a if m >= 0 else (-1) ** m * np.conj(a)

    def __call__(self, f, filt):
        if (f, filt) not in self.maps:
            assert self.lmax == LMAX
            self.maps[f, filt] = sum(
                r[l] * self.coefficient(x, l, m) * sYlm(f.spin, l, m, *self.angles)
                for x, r in response(f, filt, T, {}).items()
                for l in range(abs(f.spin), LMAX + 1) for m in range(-l, l + 1))
        return self.maps[f, filt]

    def expr(self, x, fields):
        total = 0
        for (scan, sky, filt), c in x.terms.items():
            v = number(c, x, VALUES)[0]
            for f in scan:
                v = v * (np.conj(fields[f.atom.name]) if f.conj else fields[f.atom.name])
            total = total + v * (self(sky, filt) if sky else 1)
        return total


def random_sky(rng):
    alm = rng.normal(size=(3, hp.Alm.getsize(LMAX))) + 1j * rng.normal(size=(3, hp.Alm.getsize(LMAX)))
    ell, m = hp.Alm.getlm(LMAX)
    alm[:, m == 0] = alm[:, m == 0].real
    alm[1:, ell < 2] = 0
    return alm


def compare(case, H, alm):
    """(value of SBM, value of spinspec) for every solved component."""
    nside = H[0].nside
    data, basis, m = case(sbm.Sky.from_alm(alm, nside), H)
    theirs = sbm.map_make(data, basis)
    maps, hits = our_h(H, m)
    K, sky = m.kernels(maps, hits, VALUES), SkyMaps(alm, nside)
    solved = ~np.any([np.isnan(v) for v in K.values()], axis=0)
    out = {c: (theirs.component(*c), np.where(solved, sky.expr(m.component(*c), K), np.nan)) for c in basis.full}
    return out, theirs, m, (maps, hits)


@pytest.mark.parametrize("case", CASES)
def test_maps_are_those_of_SBM(case, rng):
    out, theirs, m, _ = compare(case, scans(rng, hp.nside2npix(NSIDE)), random_sky(rng))
    assert theirs.mask.all() and tuple(out) == m.basis.full
    for a, b in out.values():
        np.testing.assert_allclose(b, a, atol=1e-11 * np.abs(a).max(), rtol=0)
    if (0, 0) in out:
        np.testing.assert_array_equal(theirs.iqu[1] + 1j * theirs.iqu[2], theirs.component(*m.basis.polarization))


@pytest.mark.parametrize("case", [ideal_hwp, non_ideal_hwp, synchronous, pointing_hwp, wedge])
def test_hwp_angle_error_is_that_of_SBM(case, rng):
    """Halving δ divides the difference between first-order shift_hwp and the full hwp_angle_error by 4.

    In the difference of the maps for ±δ, δ² cancels, which isolates the first order. The rest is δ³, divided by 8.
    If the first order were wrong, both ratios would approach 1/2.
    """
    H = scans(rng, hp.nside2npix(4), 20, [(n, m) for n in range(7) for m in range(-48, 49)])
    alm = random_sky(rng)

    def difference(size):
        plus, minus = (compare(with_angle_error(case, x), H, alm)[0] for x in (size, -size))
        d = {c: (plus[c][1] - plus[c][0], minus[c][1] - minus[c][0]) for c in plus}
        return np.linalg.norm([a for a, _ in d.values()]), np.linalg.norm([a - b for a, b in d.values()])

    (full, first), (half, first_half) = difference(1), difference(0.5)
    assert 0.24 < half / full < 0.26 and 0.12 < first_half / first < 0.13


@pytest.mark.parametrize("angle", [0, 0.37])
def test_mueller_is_that_of_SBM(angle, rng):
    """A comparison by components, including a detector with a polarization angle and hwp_ip with only 4f leakage."""
    sky, maps = sbm.Sky.from_alm(alm := random_sky(rng), 2), SkyMaps(alm, 2)
    M, harmonics = plate()
    leak = Mueller(QI=0.06 * cos(4 * phi + 0.3), UI=0.06 * cos(4 * phi + 0.3 - pi / 2), frame="telescope")
    pairs = [(M.signal(T, P, angle), sy.sky_signal(sky, hwp=True, pol_angle_rad=angle)
              + sy.hwp_mueller(sky, harmonics, pol_angle_rad=angle)),
             (leak.signal(T, P), sy.sky_signal(sky, hwp=True) + sy.hwp_ip(sky, 0.06, 0.3))]
    for ours, theirs in pairs:
        assert set(theirs.couples) == set(ours.couples)
        for c in ours.couples:
            np.testing.assert_allclose(maps.expr(ours.component(*c), {}), theirs.component(*c), atol=1e-13)


@pytest.mark.parametrize("hwp, templates", [(False, []), (True, []), (False, [(1, 0), (3, 0)]), (True, [(1, 0), (0, 4)])])
def test_matrix_is_that_of_SBM(hwp, templates, rng):
    """A_ij = w_i w_j h_{i-j}, with w = 1 for (0,0) and 1/2 otherwise."""
    H = scans(rng, hp.nside2npix(2))[:1]
    basis = sbm.Basis.iqu(hwp).extend(templates)
    m = map_make((h, with_hwp if hwp else ideal), Basis.iqu(hwp).extend(templates))
    assert tuple(basis.full) == m.basis.full
    A, w = sbm.orientation_matrix(H[0], basis), basis.weights
    for i, k in enumerate(m.basis.full):
        for j, l in enumerate(m.basis.full):
            want = scan_value(m.system.matrix(k, l), our_h(H, m)[0], {})
            np.testing.assert_allclose(A[:, i, j], w[i] * w[j] * want, atol=1e-15)


def test_same_pixels_are_left_out(rng):
    """Pixels without hits, and pixels with too few orientations."""
    pixels = np.repeat(np.arange(48), 6)
    pixels = pixels[pixels != 5]
    a = rng.uniform(0, 2 * np.pi, pixels.size)
    a[pixels == 9], a[pixels == 20] = 0.3, np.where(np.arange(6) % 2, 0.3, 1.1)
    H = [sbm.HMaps.from_samples(2, pixels, a, couples=COUPLES)] * 2
    sky = sbm.Sky.from_alm(random_sky(rng), 2)
    model = sy.sky_signal(sky) + offset(sky, r1, c1)
    theirs = sbm.map_make((H[0], model), sbm.Basis.iqu(False))
    m = map_make((h, ideal.displace(rho[1], psi + chi[1])), Basis.iqu())
    maps, hits = our_h(H, m)
    for v in m.kernels(maps, hits).values():
        np.testing.assert_array_equal(np.isnan(v), ~theirs.mask)
    assert set(np.flatnonzero(~theirs.mask)) == {5, 9, 20}


@pytest.mark.parametrize("case", [pair_difference, pointing_hwp, synchronous, two_scans])
def test_spectra_of_the_maps_of_SBM(case, rng, sky):
    """The expected C_ℓ of the SBM maps (exact, by putting in the a_ℓm of the sky one at a time) against the derived formula.

    The part of sky-independent signals is the C_ℓ of the map for a sky of 0.
    The a_ℓm are summed with pixel weights that integrate Y_ℓm exactly for ℓ ≤ 2 LMAX. Then both sides are exactly equal,
    even if K has components at larger ℓ.
    """
    nside = 4
    npix = hp.nside2npix(nside)
    H, angles = scans(rng, npix), hp.pix2ang(nside, np.arange(npix))
    ylm = {(s, L): np.array([sYlm(s, l, m, *angles).conj() for l in range(L + 1) for m in range(-l, l + 1)])
           for s, L in [(s, 2 * LMAX) for s in range(-6, 7)] + [(2, LMAX), (-2, LMAX)]}
    ell_of = np.repeat(np.arange(LMAX + 1), 2 * np.arange(LMAX + 1) + 1)
    weight = np.linalg.pinv(ylm[0, 2 * LMAX]) @ (np.arange((2 * LMAX + 1) ** 2) == 0) * np.sqrt(4 * np.pi)
    assert np.abs(weight.imag).max() < 1e-12
    analyze = lambda x, s, L: ylm[s, L] @ (x * weight.real)
    pp, pc = np.zeros(LMAX + 1, complex), np.zeros(LMAX + 1, complex)
    ls, ms = hp.Alm.getlm(LMAX)

    def polarization(alm):
        data, basis, m = case(sbm.Sky.from_alm(alm, nside), H)
        return sbm.map_make(data, basis).component(*basis.polarization), m

    fixed, m = polarization(np.zeros((3, ls.size), complex))
    a, b = analyze(fixed, 2, LMAX), analyze(fixed.conj(), -2, LMAX)
    np.add.at(pp, ell_of, a * a.conj() / (2 * ell_of + 1))
    np.add.at(pc, ell_of, a * b.conj() / (2 * ell_of + 1))
    assert np.abs(fixed).max() > 0.1 if case is synchronous else np.abs(fixed).max() == 0
    for i, (l, mm) in enumerate(zip(ls, ms)):
        for unit in (1, 1j)[: 1 if mm == 0 else 2]:
            p = {}
            for x in "TEB" if l >= 2 else "T":
                alm = np.zeros((3, ls.size), complex)
                alm["TEB".index(x), i] = unit
                z = polarization(alm)[0] - fixed
                p[x] = analyze(z, 2, LMAX), analyze(z.conj(), -2, LMAX)
            for x in p:
                for y in p:
                    c = sky.get(x + y, sky.get(y + x))
                    if c is not None:
                        c = c[l] * (1 if mm == 0 else 0.5)
                        for total, k in ((pp, 0), (pc, 1)):
                            np.add.at(total, ell_of, c * p[x][0] * p[y][k].conj() / (2 * ell_of + 1))
    K, k_lm = m.kernels(*our_h(H, m), VALUES), {}
    for a in m._used():
        a_lm = analyze(K[a.name], a.spin, 2 * LMAX)
        k_lm[a.name] = np.zeros((2 * LMAX + 1, 4 * LMAX + 1), complex)
        for l in range(abs(a.spin), 2 * LMAX + 1):
            k_lm[a.name][l, 2 * LMAX - l:2 * LMAX + l + 1] = a_lm[l * l:(l + 1) ** 2]
    out = {k: v.evaluate(LMAX, VALUES, sky, k_lm) for k, v in eb_spectra(m.P).items()}
    scale = np.abs(pp).max()
    np.testing.assert_allclose(out["EE"], (pp + pc).real / 2, atol=1e-12 * scale)
    np.testing.assert_allclose(out["BB"], (pp - pc).real / 2, atol=1e-12 * scale)
    np.testing.assert_allclose(out["EB"], pc.imag / 2, atol=1e-12 * scale)
    np.testing.assert_allclose(power_spectrum(m.P).evaluate(LMAX, VALUES, sky, k_lm), pp, atol=1e-12 * scale)
    assert np.abs(pc.imag).max() > 1e-6 * scale and np.abs(pp - pc)[2:].min() > 1e-3 * scale
