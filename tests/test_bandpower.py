"""Values of mixing matrices, bins, and recovering the original C_ℓ."""

import numpy as np
import pytest

from spinspec import Basis, Bins, Coeff, Scan, eb_spectra, map_make, mixing_matrix, pi
from test_compact import P, T, VALUES, random_scan, reader
from test_mask import FULL, V, W, front, full_sky, h, ideal, matrices, pair, spectra, value  # noqa: F401 (full_sky is a fixture)
from test_maps import NSIDE, on_pixels
from test_numeric import LMAX

hp = pytest.importorskip("healpy")
OPTIONS = {"lmax_scan": 20, "iterations": 8}
NAMES = ("TT", "EE", "BB", "EB", "TE", "TB")
ELL = np.arange(3 * NSIDE)


@pytest.fixture()
def masks():
    """Masks for P̂ and T̂ that use about half of the sky."""
    x, _, z = hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    return {"W": np.clip(3 * (z + 0.2), 0, 1), "V": np.clip(3 * (x + 0.3), 0, 1)}


@pytest.fixture()
def smooth():
    """A smooth sky C_ℓ (ℓ < 3 nside)."""
    return {k: a / (ELL + 2.0) ** p for k, a, p in
            (("TT", 5, 2), ("EE", 1, 1.5), ("BB", 0.1, 1), ("TE", 0.5, 2), ("TB", 0.2, 1), ("EB", -0.1, 1))}


# ---------------------------------------------------------------- values


def test_mixing_matrix_is_the_printed_formula(sphere, random_alm):
    """Compare with the value read back from the LaTeX output (a sum over 3j symbols)."""
    m = mixing_matrix(W, V)
    alm, grid, names = random_scan([W * V], sphere, random_alm)
    want = matrices(m.definitions(), reader({}, sphere, grid, names))
    maps = on_pixels(alm, {f.atom for scan, *_ in (W * V).terms for f in scan})
    got = m.evaluate_maps(LMAX, {k: x.real for k, x in maps.items()}, **OPTIONS).blocks
    assert set(got) == set(want) and len(got) == 8
    for (a, x), M in want.items():
        first = 0 if a == "TT" else 2  # ℓ < 2 is not used
        np.testing.assert_allclose(got[a, x][first:, first:], M[first:, first:], atol=1e-8, err_msg=f"{a} {x}")


def test_value_is_the_printed_formula(sphere, random_alm, full_sky):
    """Ĉ = (uncoupled terms) + Σ M^{-1} D. With a sky limited to ℓ ≤ lmax, nothing leaks in from above, and this is exact."""
    cl = spectra(pair, (W, W))
    exprs = cl["TE"].source.first
    alm, *_ = random_scan(exprs, sphere, random_alm)
    alm["W"][0, LMAX] += 8  # a mask with a large mean, so that M is invertible
    grid = {"W": sphere.field(alm["W"], 0).real}
    maps = on_pixels(alm, {f.atom for x in exprs for scan, *_ in x.terms for f in scan})
    M = mixing_matrix(W).evaluate_maps(LMAX, maps, **OPTIONS)
    for name, s in cl.items():
        d = s.decouple()
        rest = {a: d.rest[a].evaluate(LMAX, VALUES, full_sky, alm).real if a in d.rest else np.zeros(LMAX + 1)
                for a in d.mixing.related(name)}
        want = M.decouple(rest)[name] + value(reader({}, sphere, grid, {}, full_sky).read(front(d)), s.lmin, LMAX)
        got = d.evaluate_maps(LMAX, VALUES, full_sky, maps, **OPTIONS)
        assert np.abs(M.decouple(rest)[name]).max() > 1e-3, name
        np.testing.assert_allclose(got, want, atol=1e-7 * np.abs(want).max(), err_msg=name)


@pytest.mark.parametrize("name", NAMES)
def test_ideal_map_gives_back_the_sky(name, masks, smooth):
    """For a map without errors, the original sky comes back. Only leakage near the upper end differs."""
    d = eb_spectra(W * P, V * T, FULL)[name].decouple()
    top, first = 30, 0 if name == "TT" else 2
    sky = {k: np.where(ELL >= first, x, 0) for k, x in smooth.items()}
    closed = d.evaluate_maps(top, {}, {k: x[: top + 1] for k, x in sky.items()}, masks)
    np.testing.assert_allclose(closed, sky[name][: top + 1], atol=1e-10)
    assert closed.shape == (top + 1,) and closed.dtype == float

    group = d.mixing.related(name)
    M = mixing_matrix(W, V).evaluate_maps(ELL[-1], masks).blocks
    above = np.concatenate([sum(M[a, x][first: top + 1, top + 1:] @ sky[x][top + 1:] for x in group) for a in group])
    square = np.block([[M[a, x][first: top + 1, first: top + 1] for x in group] for a in group])
    leak = np.linalg.solve(square, above).reshape(len(group), -1)[group.index(name)]
    got = d.evaluate_maps(top, {}, sky, masks)
    assert np.abs(leak).max() > 1e-8
    np.testing.assert_allclose(got[first:], sky[name][first: top + 1] + leak, atol=1e-10)


@pytest.mark.parametrize("dl", [False, True])
def test_spectrum_flat_in_each_bin_is_recovered(dl, masks, rng):
    """If C_ℓ (D_ℓ with dl=True) of the sky is constant within bins, the same values come back. Bin widths may differ."""
    bins = Bins([2, 3, 5, 10, 16, 23, 31], dl=dl)
    levels = {k: rng.uniform(0.5, 1.5, len(bins)) for k in NAMES}
    f = ELL[: bins.lmax + 1] * (ELL[: bins.lmax + 1] + 1) / (2 * np.pi) if dl else np.ones(bins.lmax + 1)
    sky = {k: np.r_[0, 0, np.repeat(x, np.diff(bins.edges)) / f[2:]] for k, x in levels.items()}
    for name, s in eb_spectra(W * P, V * T, FULL).items():
        np.testing.assert_allclose(bins.mean(sky[name]), levels[name], atol=1e-12)
        np.testing.assert_allclose(s.decouple().evaluate_maps(bins, {}, sky, masks), levels[name], atol=1e-10, err_msg=name)


@pytest.mark.parametrize("dl", [False, True])
def test_against_namaster(dl, masks, rng):
    """Compare the C_ℓ recovered from noise maps, and the mixing matrices, with NaMaster."""
    nmt = pytest.importorskip("pymaster")
    bins = Bins([2, 3, 4, 8, 15, 22, 30, 38], dl=dl)
    options = {"lmax": bins.lmax, "lmax_mask": 3 * NSIDE - 1, "n_iter": 3, "n_iter_mask": 3}
    t, q, u = rng.normal(size=(3, hp.nside2npix(NSIDE)))
    field = {"T": nmt.NmtField(masks["V"], [t], **options), "P": nmt.NmtField(masks["W"], [q, u], **options)}
    theirs = nmt.NmtBin.from_edges(bins.edges[:-1], bins.edges[1:], is_Dell=dl)
    np.testing.assert_allclose(bins.ell, theirs.get_effective_ells())
    ours, by_ell = (mixing_matrix(W, V).evaluate_maps(x, masks) for x in (bins, bins.lmax))
    for a, b, names in (("T", "T", ["TT"]), ("T", "P", ["TE", "TB"]), ("P", "P", ["EE", "EB", "BE", "BB"])):
        w = nmt.NmtWorkspace.from_fields(field[a], field[b], theirs)
        coupled = nmt.compute_coupled_cell(field[a], field[b])
        want = dict(zip(names, w.decouple_cell(coupled)))
        got = ours.decouple({k: x for k, x in zip(names, coupled) if k != "BE"})
        for name, x in got.items():
            np.testing.assert_allclose(x, want[name], atol=1e-10 * np.abs(want[name]).max(), err_msg=name)
        n = bins.lmax + 1
        M = w.get_coupling_matrix().reshape(n, len(names), n, len(names))
        for (x, y), block in by_ell.blocks.items():
            if x in names:
                full = M[:, names.index(x), :, names.index(y)]
                if x == "EB":  # here, EB = BE are combined
                    full = full + M[:, names.index("EB"), :, names.index("BE")]
                np.testing.assert_allclose(block[2:, 2:], full[2:, 2:], atol=1e-11, err_msg=f"{x} {y}")


def test_scan_errors_in_bins(masks, smooth):
    """With systematics too, the value is the C_ℓ of the masked map, binned and recovered. Pixels may be unobserved."""
    U, c = Scan("U", 2), Coeff("c", real=True)
    cl = eb_spectra(W * (P + c * U * T), W * T, FULL)
    phase = np.exp(1j * np.linspace(0, 50, masks["W"].size))
    maps = {"W": masks["W"], "U": np.where(masks["W"] == 0, np.nan, phase)}
    bins = Bins([2, 4, 9, 17, 25])
    coupled = {k: cl[k].evaluate_maps(bins.lmax, {"c": 0.3}, smooth, maps).real for k in ("EE", "BB")}
    want = mixing_matrix(W).evaluate_maps(bins, maps).decouple(coupled)
    for k in ("EE", "BB"):
        got = cl[k].decouple().evaluate_maps(bins, {"c": 0.3}, smooth, maps)
        assert got.shape == (4,)
        np.testing.assert_allclose(got, want[k], rtol=1e-12)
        assert np.abs(got / cl[k].decouple().evaluate_maps(bins, {"c": 0}, smooth, maps) - 1).max() > 0.01


def test_from_the_tod_to_the_restored_spectrum():
    """End to end: simulated TOD → least-squares maps → mask → C_ℓ → recovered C_ℓ, against h → K → the derived formula.

    The left side is the exact average: the sum of the C_ℓ of maps with one a_ℓm set to 1 at a time. No random sky is used.
    The scan points toward six points near the equator, and the region near the equator is taken as unobserved.
    """
    lsky, lmax, npix = 6, 8, hp.nside2npix(NSIDE)
    theta, phi = hp.pix2ang(NSIDE, np.arange(npix))
    lat = np.abs(90 - np.degrees(theta))
    w = (1 - np.cos(np.pi * np.clip((lat - 15) / 35, 0, 1))) / 2
    hits = np.where(lat < 10, 0, 6)
    south = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
    east = np.array([-np.sin(phi), np.cos(phi), 0 * phi])
    to = np.array([[np.cos(x), np.sin(x), 0.05 * (-1) ** i] for i, x in enumerate([0.1, 0.8, 1.2, 2.1, 3.9, 5.5])])
    psi_1 = np.arctan2(to @ east, to @ south) + 0.3  # rotated, so that EB and TB appear too

    g1, g2 = (Coeff("g", real=True, det=i) for i in (1, 2))
    gains = {g1.name: 0.2, g2.name: -0.1}
    m = map_make([(h, (1 + g1) * ideal), (h.rotate(pi / 2), (1 + g2) * ideal)], Basis.iqu())
    K = m.kernels({h(n).name: np.exp(1j * n * psi_1).mean(0) for n in (2, 4)}, hits)
    assert np.isnan(K[m._used()[0].name][lat < 10]).all()

    angle = np.concatenate([psi_1, psi_1 + np.pi / 2])  # detectors 1 and 2
    gain = 1 + np.repeat(list(gains.values()), 6)[:, None]
    design = np.stack([np.ones_like(angle), np.cos(2 * angle), np.sin(2 * angle)], axis=-1).transpose(1, 0, 2)
    solve = np.linalg.pinv(design)

    ell = np.arange(lmax + 1)
    inside = (ell >= 2) & (ell <= lsky)
    sky = {k: inside * a / (ell + 1.0) for k, a in (("TT", 3), ("EE", 1), ("BB", 0.3), ("TE", 0.8))}
    root = {"T": [("T", np.sqrt(sky["TT"]))], "B": [("B", np.sqrt(sky["BB"]))]}  # for TE, T and E share a component
    shared = np.divide(sky["TE"], np.sqrt(sky["TT"]), out=np.zeros(lmax + 1), where=inside)
    root["T"].append(("E", shared))
    root["E"] = [("E", np.sqrt(sky["EE"] - shared**2))]
    masked = np.zeros((6, lmax + 1))
    for parts in root.values():
        for l in range(2, lsky + 1):
            for k in range(l + 1):
                for unit in ([1] if k == 0 else [np.sqrt(0.5), 1j * np.sqrt(0.5)]):
                    alm = {x: np.zeros(hp.Alm.getsize(lsky), complex) for x in "TEB"}
                    for x, size in parts:
                        alm[x][hp.Alm.getidx(lsky, l, k)] = unit * size[l]
                    t, (q, u) = hp.alm2map(alm["T"], NSIDE), hp.alm2map_spin([alm["E"], alm["B"]], NSIDE, 2, lsky)
                    tod = gain * (t + q * np.cos(2 * angle) + u * np.sin(2 * angle))
                    masked += hp.alm2cl(hp.map2alm(w * np.einsum("pij,jp->ip", solve, tod), lmax, iter=3))
    masked = dict(zip(("TT", "EE", "BB", "TE", "EB", "TB"), masked))

    maps = {"W": w, **K}
    cl = eb_spectra(W * m.P, W * m.T)
    M = mixing_matrix(W).evaluate_maps(lmax, maps)
    for name, s in cl.items():
        want, first = M.decouple(masked)[name], s.lmin
        got = s.decouple().evaluate_maps(lmax, gains, sky, maps)
        # a difference from the pixel size remains (1/4 of it when nside is doubled)
        np.testing.assert_allclose(got[first:], want[first:], atol=1e-3 * np.abs(want).max(), err_msg=name)
        no_error = s.decouple().evaluate_maps(lmax, dict.fromkeys(gains, 0), sky, maps)
        assert np.abs(want - no_error).max() > 0.05 * np.abs(want).max(), name


# ---------------------------------------------------------------- errors


def test_narrow_mask_needs_wide_bins(smooth):
    z = hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE)))[2]
    narrow = {"W": np.clip(8 * (z - 0.85), 0, 1)}
    d = eb_spectra(W * P, stats=FULL)["BB"].decouple()
    with pytest.raises(ValueError, match="mixing matrix of EE and BB.*Bins"):
        d.evaluate_maps(30, {}, smooth, narrow)
    with pytest.raises(ValueError, match="wider bins"):
        d.evaluate_maps(Bins(range(2, 31, 2)), {}, smooth, narrow)
    assert mixing_matrix(W).evaluate_maps(Bins([2, 16, 31]), narrow).condition("BB") < 100
    assert np.isfinite(d.evaluate_maps(Bins([2, 16, 31]), {}, smooth, narrow)).all()


def test_errors(masks, smooth):
    for edges in ([2], [2, 2], [5, 3], [-1, 3], [2.0, 5.0], [[2, 3]]):
        with pytest.raises(ValueError, match="bin edges"):
            Bins(edges)
    with pytest.raises(ValueError, match="ell = 1"):
        Bins([0, 5], dl=True)
    with pytest.raises(ValueError, match="up to ell = 9"):
        Bins([2, 10]).mean(np.ones(9))

    d = eb_spectra(W * P, V * T, FULL)
    with pytest.raises(ValueError, match="bins for BB must start at ell = 2"):
        d["BB"].decouple().evaluate_maps(Bins([0, 5, 10]), {}, smooth, masks)
    assert len(d["TT"].decouple().evaluate_maps(Bins([0, 5, 10]), {}, smooth, masks)) == 2
    with pytest.raises(ValueError, match="at least ell = 10"):
        d["BB"].decouple().evaluate_maps(10, {}, {k: x[:10] for k, x in smooth.items()}, masks)
    with pytest.raises(ValueError, match="must be 2 or larger"):
        d["BB"].decouple().evaluate_maps(1, {}, smooth, masks)
    with pytest.raises(KeyError, match="V"):
        mixing_matrix(W, V).evaluate_maps(10, {"W": masks["W"]})

    M = mixing_matrix(W, V).evaluate_maps(10, masks)
    with pytest.raises(ValueError, match="also needs EE"):
        M.decouple({"BB": smooth["BB"]})
    with pytest.raises(ValueError, match="'BE' cannot be used"):
        M.decouple({"BE": smooth["BB"]})
    with pytest.raises(ValueError, match="up to ell = 10"):
        M.decouple({"TT": smooth["TT"][:10]})
