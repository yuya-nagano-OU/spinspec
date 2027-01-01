"""Checks before evaluating: which inputs are needed, and values that contradict the assumptions."""

import warnings

import numpy as np
import pytest

from spinspec import (
    Basis, Coeff, Mask, Mueller, Orientation, Re, Scan, SignalModel, Sky, SkyStats,
    cis, conj, cos, eb_spectra, eth, map_make, phase, phi, pi, power_spectrum, psi,
)
from spinspec.numeric import conjugate_alm

T, P, W = Sky("T", 0, real=True), Sky("P", 2), Mask("W")
h = Orientation()
ideal = T + Re(P * cis(-2 * psi))
g1, g2 = (Coeff("g", real=True, det=i) for i in (1, 2))


def pair():
    return map_make([(h, (1 + g1) * ideal), (h.rotate(pi / 2), (1 + g2) * ideal)], Basis.iqu())


@pytest.mark.parametrize("method", ["evaluate", "evaluate_maps"])
@pytest.mark.parametrize("key", ["EB", "BE", ("E", "B"), ("B", "E")])
def test_direct_only_correlations(method, key):
    pol = phase(-2, pi / 8) * P
    unit = np.array([0., 0., 1.])
    sky = {"EE": 2 * unit, "BB": unit, key: 0.25 * unit, "unrelated": [1]}
    bb = eb_spectra(pol)["BB"]
    with pytest.raises(ValueError, match="without this correlation.*SkyStats"):
        getattr(bb, method)(2, sky=sky)
    assert getattr(bb, method)(2, sky={**sky, key: 0 * unit})[2] == pytest.approx(1.5)
    full = eb_spectra(pol, stats=SkyStats(nonzero=["EB"]))["BB"]
    assert getattr(full, method)(2, sky=sky)[2] == pytest.approx(1.25)


MASK_LM = np.zeros((4, 7), complex)     # the full-sky mean, and a component at ℓ1 = 3
MASK_LM[0, 3], MASK_LM[3, 3] = 1, 0.5
X, V = Scan("X", 2), Scan("V", 0, real=True)
ROTATED = phase(-2, 0.3) * P
# (P̂, T̂, second map), and which of the EB and TB taken as 0 affect the values {spectrum: pairs}
ESTIMATES = {
    "no error": ((P, T, None), {"EB": "EB", "TB": "TB"}),
    "rotation": ((ROTATED, T, None), {"EE": "EB", "BB": "EB", "EB": "EB", "TE": "TB", "TB": "TB"}),
    "leakage of T": ((P + X * T, T, None), {"EB": "EB", "TB": "TB"}),
    "real scan field": ((P + V * P, T, None), {"EB": "EB", "TB": "TB"}),
    "mask": ((W * P, W * T, None), {"EB": "EB", "TB": "TB"}),
    "mask and rotation": ((W * ROTATED, W * T, None), {"EE": "EB", "BB": "EB", "EB": "EB", "TE": "TB", "TB": "TB"}),
    "mask and leakage of T": ((W * (P + X * T), W * T, None), {"EE": "TB", "BB": "TB", "EB": "EB TB", "TB": "TB"}),
    "two maps": ((W * P, W * T, (V * P, V * T)), {"EB": "EB", "BE": "EB", "TB": "TB", "BT": "TB"}),
}


@pytest.mark.parametrize("label", ESTIMATES)
def test_only_correlations_that_change_the_value_are_refused(label, random_alm, rng):
    """Vary EB or TB in the formula derived with them. The formula without them must refuse exactly the pairs that matter."""
    (pol, temp, other), affects = ESTIMATES[label]
    lmax, n = 3, 6
    real = lambda a: (a + conjugate_alm(a, 0)) / 2
    scan = {"W": real(random_alm(0)), "V": real(random_alm(0)), "X": random_alm(2)}
    sky = {k: rng.uniform(1, 2, n) for k in ("TT", "EE", "BB", "TE")}
    default = eb_spectra(pol, temp, other=other)
    kept = eb_spectra(pol, temp, SkyStats(nonzero=["EB", "TB"]), other)
    for name, s in default.items():
        value = lambda x, **more: x.evaluate(lmax, sky={**sky, **more}, scan=scan)
        zero = value(s)
        size = max(np.abs(zero).max(), 1)
        for pair, rest in (("EB", "TB"), ("TB", "EB")):
            given = rng.uniform(1, 2, n)
            change = np.abs(value(kept[name], **{pair: given, rest: 0 * given}) - zero).max() / size
            if pair in affects.get(name, "").split():
                assert change > 1e-4, (name, pair)
                with pytest.raises(ValueError, match="without this correlation"):
                    value(s, **{pair: given})
            else:
                assert change < 1e-13, (name, pair)
                np.testing.assert_array_equal(value(s, **{pair: given}), zero)


def test_neglected_correlations_without_e_and_b():
    """C^{PP} = EE + BB of `power_spectrum` does not depend on EB, and C^{PP*} does."""
    unit = np.array([0., 0., 1.])
    sky = {"EE": 2 * unit, "BB": unit, "EB": unit}
    assert power_spectrum(P).evaluate(2, sky=sky)[2] == 3
    with pytest.raises(ValueError, match="without this correlation"):
        power_spectrum(P, conj(P)).evaluate(2, sky=sky)


def test_correlations_without_effect_need_no_values():
    """If EB is kept but does not affect the values, it is not listed, and need not be passed."""
    stats = SkyStats(nonzero=["EB"])
    masked = eb_spectra(W * P, stats=stats)
    assert masked["BB"].required_inputs().sky == (("B", "B"), ("E", "E"))
    assert masked["EB"].required_inputs().sky == (("E", "B"),)
    for s in masked.values():
        assert {pair for t in s.terms for pair in t.sky} == set(s.required_inputs().sky)
    sky = {"EE": np.ones(6), "BB": np.ones(6)}
    want = eb_spectra(W * P)["BB"].evaluate(3, sky=sky, scan={"W": MASK_LM})
    np.testing.assert_array_equal(masked["BB"].evaluate(3, sky=sky, scan={"W": MASK_LM}), want)


def test_foreground_correlations_even_when_the_cross_term_was_removed():
    stats = SkyStats(zero=[("B", "B_dust")])
    bb = eb_spectra(P + Sky("P_dust", 2), stats=stats)["BB"]
    sky = {"BB": np.ones(3), ("B_dust", "B_dust"): np.ones(3), "TB": np.ones(3)}
    assert bb.evaluate(2, sky=sky)[2] == 2
    with pytest.raises(ValueError, match="B_dust"):
        bb.evaluate(2, sky={**sky, ("B_dust", "B"): np.ones(3)})


def test_coupled_spectra_must_share_the_same_ell_range():
    hp = pytest.importorskip("healpy")
    bb = eb_spectra(W * P)["BB"]
    z = hp.pix2vec(8, np.arange(hp.nside2npix(8)))[2]
    maps = {"W": (1 + z**3) / 2}
    sky = {"EE": [0, 0, 0, 0, 1], "BB": np.zeros(4), "TT": [0]}
    with pytest.raises(ValueError, match="EE.*4.*BB.*3|BB.*3.*EE.*4"):
        bb.evaluate_maps(2, sky=sky, maps=maps, lmax_scan=4)
    values = bb.evaluate_maps(2, sky={**sky, "BB": np.zeros(5)}, maps=maps, lmax_scan=4)
    # W = 1/2 + (3/10) P_1 + (1/5) P_3. Only P_3 contributes to the odd parity of ℓ2=4 → ℓ=2.
    # (3 4 2; 0 -2 2)^2 = 1/21, and C_3 of W is 4π/(25×49).
    assert values[2].real == pytest.approx(7 * 9 / (25 * 49 * 21), rel=1e-4)
    with pytest.raises(ValueError, match="equal lengths"):
        bb.evaluate(2, sky=sky, scan={"W": np.zeros((4, 7))}, method="3j")


@pytest.mark.parametrize("method", ["fast", "3j"])
def test_coupled_spectra_must_reach_lmax(method):
    """Cutting all arrays to the same short length does not silently give values that are too small."""
    bb = eb_spectra(W * P)["BB"]
    value = lambda n, lmax: bb.evaluate(lmax, sky={"EE": np.ones(n), "BB": np.zeros(n)}, scan={"W": MASK_LM}, method=method).real
    full = value(9, 5)
    assert full[2:].min() > 1e-3
    for n in (4, 5):
        with pytest.raises(ValueError, match=f"at least ell = 5 .*EE: ell = {n - 1}"):
            value(n, 5)
    assert value(6, 5)[5] < 0.9 * full[5]           # reaching exactly lmax is allowed, but the upper end is too small (README)
    np.testing.assert_allclose(value(20, 5), full)  # the mask has ℓ1 ≤ 3, so nothing above ℓ = 8 matters


def test_short_masked_input_is_refused_like_the_decoupled_one():
    hp = pytest.importorskip("healpy")
    bb = eb_spectra(W * P)["BB"]
    maps = {"W": hp.pix2vec(8, np.arange(hp.nside2npix(8)))[2] ** 2}
    for spectrum in (bb, bb.decouple()):
        with pytest.raises(ValueError, match="at least ell = 10"):
            spectrum.evaluate_maps(10, sky={"EE": np.ones(5), "BB": np.zeros(5)}, maps=maps)


def test_a_short_leak_spectrum_is_refused():
    """Only the TT multiplied by a scan field is short. BB has only an uncoupled term, so a short BB is fine."""
    X = Scan("X", 2)
    x = np.zeros((5, 9), complex)
    x[3, 4] = x[4, 5] = 1
    bb = eb_spectra(P + X * T)["BB"]
    value = lambda **sky: bb.evaluate(4, sky=sky, scan={"X": x}).real
    full = value(BB=np.zeros(9), TT=np.ones(9))
    assert full[2:].min() > 1e-3
    for n in (4, 5, 8):
        with pytest.raises(ValueError, match=f"TT: ell = {n - 1}"):
            value(BB=np.zeros(9), TT=np.ones(n), unrelated=np.ones(30))
    np.testing.assert_allclose(value(BB=np.zeros(5), TT=np.ones(9)), full)


def test_only_used_sky_arrays_are_checked():
    bb = eb_spectra(P)["BB"]
    for invalid in ([], 1.0, np.ones((3, 1))):
        with pytest.raises(ValueError, match="BB.*one-dimensional"):
            bb.evaluate(2, sky={"BB": invalid})
    assert bb.evaluate(2, sky={"BB": [0, 0, 1], "TT": []})[2] == 1


def test_short_filter_names_coefficient_and_required_ell():
    beam = Coeff("beam", ell=True, real=True)
    bb = eb_spectra(beam * P)["BB"]
    with pytest.raises(ValueError, match="beam.*ell = 3"):
        bb.evaluate(3, coeffs={"beam": np.ones(3)}, sky={"BB": np.ones(4)})


def test_pair_inputs_and_missing_keys():
    m = pair()
    needed = m.kernel_inputs()
    assert needed.h == {"h(2,0)": (2, 0), "h(4,0)": (4, 0)}
    assert needed.hits == needed.coeffs == ()
    with pytest.raises(KeyError, match=r"h\(2,0\).*h\(4,0\)"):
        m.kernels({})
    with pytest.raises(KeyError, match="hits"):
        m.kernels(dict.fromkeys(needed.h, 0), hits={})

    bb = eb_spectra(m.P)["BB"]
    full = bb.required_inputs()
    assert full.coeffs == ("g[1]", "g[2]") and full.ell_coeffs == ()
    assert full.maps == ("K[1](2,0;0,0)",)
    assert full.sky == (("B", "B"), ("T", "T"))
    masked = eb_spectra(W * m.P)["BB"].required_inputs()
    assert masked.maps == (*full.maps, "W")
    assert set(masked.sky) == set(full.sky) | {("E", "E"), ("T", "E")}
    with pytest.raises(KeyError) as exc:
        bb.evaluate_maps(2)
    assert all(k in str(exc.value) for k in (*full.coeffs, *full.maps, *map(str, full.sky)))


def test_required_inputs_after_simplifying():
    m = map_make((h, ideal), Basis.iqu())
    assert not m.kernel_inputs().h and m.kernels({}) == {}
    beam = Coeff("beam", real=True, ell=True)
    pol = (1 + g1) * (beam * P) + (g2 - g2) * h(2) * T
    bb = eb_spectra(pol)["BB"]
    req = bb.required_inputs()
    assert req.coeffs == ("g[1]",) and req.ell_coeffs == ("beam",)
    assert req.sky == (("B", "B"),) and not req.maps
    assert bb.evaluate(2, {"beam": [1, 1, 2], "g[1]": 0.5}, {"BB": [0, 0, 1]})[2] == 9
    assert not eb_spectra(P)["EB"].required_inputs().sky
    raw = power_spectrum(W * (beam * eth(T))).required_inputs()
    assert raw.ell_coeffs == ("beam",) and raw.maps == ("W",)
    cross = eb_spectra(P, other=Sky("P_dust", 2))["BB"]
    assert cross.required_inputs().sky == (("B", "B_dust"),)


def test_distinct_scans_hits_and_rotation():
    a, b = Orientation(det=1), Orientation(det=2)
    angle = Coeff("angle", real=True)
    m = map_make([(a, ideal), (b.rotate(angle), (1 + g1) * ideal)], Basis.iqu())
    req = m.kernel_inputs()
    assert req.hits == (1, 2) and req.coeffs == ("angle",)
    assert req.h == {x(n).name: (n, 0) for x in (a, b) for n in (2, 4)}
    with pytest.raises(KeyError, match=r"h\[2\].*hits.*angle"):
        m.kernels({}, hits={1: 1})
    maps = m.kernels(dict.fromkeys(req.h, 0), hits={1: 2, 2: 1}, coeffs={"angle": 0.3})
    assert set(eb_spectra(m.P)["BB"].required_inputs().maps) <= maps.keys()


def test_missing_kernels_are_explained():
    """Passing h instead of K explains how to make K. Anything else that is missing does not."""
    m, maps = pair(), {"h(2,0)": np.zeros(12), "h(4,0)": np.zeros(12)}
    sky, coeffs = {k: np.ones(4) for k in ("TT", "EE", "BB", "TE")}, {"g[1]": 0.1, "g[2]": 0}
    bb, masked = eb_spectra(m.P)["BB"], eb_spectra(W * m.P)["BB"]
    calls = [lambda: bb.evaluate_maps(2, coeffs, sky, maps), lambda: bb.evaluate(2, coeffs, sky, maps),
             lambda: masked.decouple().evaluate_maps(2, coeffs, sky, {**maps, "W": np.ones(12)}),
             lambda: m.P.evaluate_pixel(coeffs=coeffs, fields={"T": 1, "P": 1j, **maps})]
    for call in calls:
        with pytest.raises(KeyError, match=r"K\[1\]\(2,0;0,0\).*m\.kernels\(h_maps, hits\)"):
            call()
    average = eb_spectra(ideal.project(h, 2))["BB"]
    for call in (lambda: masked.evaluate_maps(2, coeffs, sky, m.kernels(maps)), lambda: average.evaluate_maps(2, {}, sky, {}),
                 lambda: bb.evaluate_maps(2, {}, sky, m.kernels(maps))):
        with pytest.raises(KeyError, match="missing: ") as error:
            call()
        assert "kernels" not in str(error.value)


@pytest.mark.parametrize("det, prefix", [(None, "h"), (1, "h[1]")])
def test_needed_maps_of_a_simple_average_show_n_and_m(det, prefix):
    """A simple average has no kernel_inputs(), but the names show the (n, m) needed (table in the README)."""
    scan = Orientation("h", det=det)
    d = T + P / 2 * cis(-2 * psi + 4 * phi) + conj(P) / 2 * cis(2 * psi - 4 * phi)
    names = eb_spectra(2 * d.project(scan, 2, -4))["BB"].required_inputs().maps
    assert set(names) == {f"{prefix}(2,-4)", f"{prefix}(4,-8)"}
    assert scan(2, -4).name == f"{prefix}(2,-4)" and scan(4, -8).name == f"{prefix}(4,-8)"


def test_forgotten_hits_are_reported():
    """In maps with h = 0 in unobserved pixels, those pixels count as pixels without leakage if no hits are given."""
    m = pair()
    seen = np.array([1, 0, 1, 0])
    maps = {"h(2,0)": 0.3 * seen, "h(4,0)": 0.1j * seen}
    with pytest.warns(UserWarning, match="hits.* in 2 pixels"):
        silent = m.kernels(maps)
    assert all(np.isfinite(x).all() for x in silent.values())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = m.kernels(maps, hits=5 * seen)                         # with hits, NaN and no warning
        m.kernels({**maps, "h(4,0)": np.full(4, 0.1)})                  # some h is not 0
        m.kernels({k: np.where(seen, x, 1e-17) for k, x in maps.items()})  # rounding errors of a cancellation
        m.kernels(dict.fromkeys(maps, np.zeros(4)))                     # a scan with h = 0
        m.kernels(dict.fromkeys(maps, 0))
    assert values
    for name, x in values.items():
        np.testing.assert_array_equal(np.isnan(x), seen == 0)
        np.testing.assert_array_equal(x[seen == 1], silent[name][seen == 1])


@pytest.mark.parametrize("fast", [False, True])
def test_hwp_inputs_include_the_matrix_and_the_rhs(fast):
    d = Mueller().signal(T, P) + g1 * cos(4 * phi)
    m = map_make((Orientation(fast_hwp=fast), d), Basis.iqu(hwp=True))
    req = m.kernel_inputs()
    assert set(req.h.values()) == ({(2, 0)} if fast else {(0, 4), (2, 0), (2, 4), (2, 8), (4, 8)})
    values = m.kernels(dict.fromkeys(req.h, 0.01))
    bb = eb_spectra(m.P)["BB"].required_inputs()
    assert bb.coeffs == ("g[1]",) and set(bb.maps) <= values.keys()


def test_pixel_value_and_mask():
    x = (1 + g1) * P + h(4) * conj(P) + h(2) * T
    fields = {"P": 1 + 2j, "T": 4, "h(4,0)": 0.25j, "h(2,0)": 0.5}
    coeffs = {"g[1]": 0.5}
    want = 1.5 * (1 + 2j) + 0.25j * (1 - 2j) + 2
    assert x.evaluate_pixel(coeffs=coeffs, fields=fields) == want
    with np.errstate(invalid="raise"):
        maps = {**fields, "W": np.array([1, 0]), "P": np.array([fields["P"], np.inf])}
        np.testing.assert_allclose((W * x).evaluate_pixel(coeffs=coeffs, fields=maps), [want, 0])
    with pytest.raises(KeyError, match="P"):
        x.evaluate_pixel(coeffs=coeffs)
    with pytest.raises(KeyError, match="g"):
        x.evaluate_pixel(fields=fields)
    for bad in (eth(T), Coeff("b", ell=True) * P):
        with pytest.raises(ValueError, match="evaluate_pixel"):
            bad.evaluate_pixel(fields=fields)


def test_indices_and_signal_conjugation():
    assert conj(ideal) == ideal and conj(cis(psi)) == cis(-psi)
    with pytest.raises(TypeError, match="conj"):
        conj("unknown")
    assert h(np.int64(2)) == h(2.0) == h(2)
    for invalid in (lambda: Sky("X", 2.9), lambda: Scan("Y", -1.5), lambda: h(2, 0.5),
                    lambda: SignalModel({(2, 1.1): P}), lambda: Basis.iqu().extend([(1.5, 0)])):
        with pytest.raises(ValueError, match="integer"):
            invalid()


def test_compact_fields_are_independent_of_latex(monkeypatch):
    from spinspec.compact import CompactSpectrum

    monkeypatch.setattr(CompactSpectrum, "latex", lambda self: "")
    pol = P + (h(2) + Scan("U", 2)) * T
    assert eb_spectra(pol)["BB"].compact().fields == {"F_{T}": h(2) + Scan("U", 2)}
    assert eb_spectra(pol, other=P)["BB"].compact().fields == {}
    cross = eb_spectra(pol, other=pol)["BB"].source
    assert cross.first == cross.second == (pol, None)
    assert cross.maps == ((pol, None), (pol, None))
