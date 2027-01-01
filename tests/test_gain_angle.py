"""Gain mismatch and polarization angle errors: agreement with the definitions in SBM 0.5 and with direct integration.

SBM 0.5:  d = Σ_n S̃_n e^{-inψ},  h_n = ⟨e^{+inψ}⟩,  ⟨d e^{inψ}⟩ = Σ_n' h_{n-n'} S̃_n'
          for an ideal detector, S̃_0 = I and S̃_2 = P/2 (S̃_-2 = P*/2)
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from direct import direct_cl
from latex_value import Reader
from spinspec import Coeff, Orientation, Sky, conj, eb_spectra, phase
from spinspec.numeric import conjugate_alm, cross_spectrum
from test_numeric import LMAX, close, terms

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import gain_angle  # noqa: E402

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
orthogonal_pair, two_detectors = (lambda: gain_angle.orthogonal_pair()[1]), (lambda: gain_angle.two_detectors()[1])
VALUES = {"g[1]": 0.05, "g[2]": -0.03, "Delta": 0.04, "Delta[1]": 0.04, "Delta[2]": -0.07}


def at_pixel(expr, psi, t, p):
    """Value in one pixel. `psi` is {name of the detector: ψ of the samples}."""
    total = 0
    for (scan, sky, _), c in expr.terms.items():
        v = complex(c.subs({s: VALUES[info[0]] for s, info in expr.symbols.items()}))
        for f in scan:
            det = f.atom.name.split("(")[0]
            v *= np.exp(1j * f.spin * psi[det]).mean()
        total += v * {"T": t, "P": np.conj(p) if sky.conj else p}[sky.atom.name]
    return total


def estimate(psi, gain, delta, t, p):
    """Make the TOD d = (1+g)[T + Re(P e^{-2i(ψ+Δ)})], and take 2⟨d e^{2iψ}⟩."""
    d = (1 + gain) * (t + (p * np.exp(-2j * (psi + delta))).real)
    return 2 * (d * np.exp(2j * psi)).mean()


def test_models_are_the_average_of_the_tod(rng):
    psi1, psi2 = rng.uniform(0, 2 * np.pi, 7), rng.uniform(0, 2 * np.pi, 5)
    t, p = 1.3, 0.4 - 0.9j
    g1, g2, d1, d2 = (VALUES[k] for k in ("g[1]", "g[2]", "Delta[1]", "Delta[2]"))
    want = (estimate(psi1, g1, d1, t, p) + estimate(psi1 + np.pi / 2, g2, d1, t, p)) / 2
    assert at_pixel(orthogonal_pair(), {"h": psi1}, t, p) == pytest.approx(want)
    want = (estimate(psi1, g1, d1, t, p) + estimate(psi2, g2, d2, t, p)) / 2
    assert at_pixel(two_detectors(), {"h[1]": psi1, "h[2]": psi2}, t, p) == pytest.approx(want)


def test_pair_is_that_of_SBM():
    """sky_signal + diff_gain of SBM ((d_1 - d_2)/2), times the phase e^{-2iΔ} of a polarization angle error."""
    g1, g2 = (Coeff("g", real=True, det=i) for i in (1, 2))
    delta = Coeff("Delta", real=True, latex=r"\Delta")
    S = {0: (g1 - g2) / 2 * T, 2: (1 + (g1 + g2) / 2) * phase(-2, delta) * P / 2}
    S[-2] = conj(S[2])
    assert orthogonal_pair() == 2 * sum(h(2 - n) * s for n, s in S.items())


def test_spectra_match_direct_integration(sphere, random_alm, sky):
    alm = {(i, n): random_alm(n) for i in (1, 2) for n in (2, 4)}
    X, Xc = [], []
    for i in (1, 2):
        gain, u = 1 + VALUES[f"g[{i}]"], np.exp(-2j * VALUES[f"Delta[{i}]"])
        H = {n: sphere.field(alm[i, n], n) for n in (2, 4)}
        one = np.ones_like(H[2])
        X += terms((gain * u / 2, one, "P"), (gain, H[2], "T"), (gain * u.conj() / 2, H[4], "P*"))
        Xc += terms((gain * u.conj() / 2, one, "P*"), (gain, H[2].conj(), "T"), (gain * u / 2, H[4].conj(), "P"))
    pp, pc = (direct_cl(sphere, X, Y, (2, t), LMAX, sky, LMAX) for Y, t in ((X, 2), (Xc, -2)))
    scan = {f"h[{i}]({n},0)": a for (i, n), a in alm.items()}
    out = {k: v.evaluate(LMAX, VALUES, sky, scan) for k, v in eb_spectra(two_detectors()).items()}
    close(out["EE"], (pp.real + pc.real) / 2)
    close(out["BB"], (pp.real - pc.real) / 2)
    close(out["EB"], pc.imag / 2)


def test_the_printed_formula_has_the_right_value(random_alm, sky):
    """Values read back from the LaTeX output, and `evaluate`."""
    model, scan, labels = two_detectors(), {}, {}
    for i in (1, 2):
        for n in (2, 4):
            x = Orientation("h", det=i)(n)
            a = scan[x.name] = random_alm(n)
            labels |= {x.latex(): a, conj(x).latex(): conjugate_alm(a, n)}
    names = {info[1]: VALUES[info[0]] for info in model.symbols.values()}
    scan_cl = lambda a, b: cross_spectrum(labels[a], labels[b])
    read = Reader(names, scan_cl, lambda a, b: sky[a + b], l1_max=LMAX, l2_max=LMAX).read
    for k, cl in eb_spectra(model).items():
        want = cl.evaluate(LMAX, VALUES, sky, scan)
        # no re(...) or im(...) is left unevaluated
        assert not any(c.has(sp.re, sp.im) for c in (*cl.direct.values(), *(p.coef for p in cl.pieces)))
        assert read(cl.latex(expand=True))({r"\ell": 3}) == pytest.approx(want[3], rel=1e-11)


def test_two_detectors_by_hand():
    want = 0
    for i in (1, 2):
        g, d = Coeff("g", real=True, det=i), Coeff("Delta", real=True, latex=r"\Delta", det=i)
        hi = Orientation("h", det=i)
        want += (1 + g) * (phase(-2, d) * P + 2 * hi(2) * T + phase(2, d) * hi(4) * conj(P)) / 2
    assert two_detectors() == want
