"""Writing a signal d, its errors, and averages over the scan."""

import re

import numpy as np
import pytest

from spinspec import Coeff, Orientation, Re, SignalModel, Sky, SpinError, cis, conj, phase, phi, pi, psi

T, P, X = Sky("T", 0, real=True), Sky("P", 2), Sky("X", 1)
h, Delta = Orientation("h"), Coeff("Delta", real=True)
ideal = T + Re(P * cis(-2 * psi))


def test_both_ways_of_writing_agree():
    assert ideal == SignalModel({(0, 0): T, (2, 0): P / 2})
    assert ideal == T + (P * cis(-2 * psi) + conj(P) * cis(2 * psi)) / 2
    assert SignalModel({(2, 0): P / 4, (-2, 0): conj(P) / 4, (0, 0): T}) == ideal  # conjugate components are filled in
    assert ideal.couples == [(0, 0), (2, 0)]


def test_test_B_comes_out_of_the_average():
    assert 2 * ideal.project(h, 2) == P + 2 * h(2) * T + h(4) * conj(P)
    assert ideal.project(h) == T + (h(-2) * P + h(2) * conj(P)) / 2
    assert ideal.project(h, -2) == conj(ideal.project(h, 2))


def test_hwp_label():
    d = T + Re(P * cis(-(2 * psi + 4 * phi)))
    assert d == SignalModel({(0, 0): T, (2, 4): P / 2})
    assert 2 * d.project(h, 2, 4) == P + 2 * h(2, 4) * T + h(4, 8) * conj(P)


def test_rotated_detector():
    """For a detector at ψ + α, shifting ψ in d and rotating h give the same average."""
    shifted = T + Re(P * cis(-2 * (psi + Delta)))
    assert ideal.project(h.rotate(Delta), 2) == phase(2, Delta) * shifted.project(h, 2)
    assert h.rotate(pi / 2)(2) == -h(2)
    assert h.rotate(pi / 2)(-1) == conj(h.rotate(pi / 2)(1))
    assert h.rotate(pi / 2).rotate(pi / 2)(1) == -h(1)
    assert h.rotate(Delta)(0) == 1


def test_wrong_signals_are_errors():
    for bad in (
        lambda: T + P * cis(-2 * psi) + T * cis(-2 * psi),      # spins 2 and 0 in the same component
        lambda: SignalModel({(2, 0): T}),
        lambda: (T + Re(P * cis(2 * psi))).project(h, 2),       # the wrong sign of ψ
        lambda: (T + Re(P * cis(-4 * psi))).project(h, 2),
        lambda: (T + P).project(h, 2),
    ):
        with pytest.raises(SpinError):
            bad()
    for bad in (lambda: (T + P * cis(-2 * psi)), lambda: Coeff("c") * ideal, lambda: SignalModel({(0, 0): 1j * T})):
        with pytest.raises(ValueError, match="is not real"):
            bad().project(h, 2)
    with pytest.raises(ValueError, match="products of sky fields"):
        ideal * ideal
    with pytest.raises(ValueError, match="integers"):
        cis(0.5 * psi)


def test_latex():
    g = Coeff("g", real=True)
    half = r"\frac{1}{2}\, "
    assert ideal.latex() == rf"T + {half}P\, e^{{-2 i \psi}} + {half}P^{{*}}\, e^{{2 i \psi}}"
    assert (T - Re(P * cis(-(2 * psi + 4 * phi)))).latex() == (
        rf"T - {half}P\, e^{{-i (2 \psi + 4 \phi)}} - {half}P^{{*}}\, e^{{i (2 \psi + 4 \phi)}}")
    assert Re(cis(phi - psi)).latex() == rf"{half}e^{{-i (\psi - \phi)}} + {half}e^{{i (\psi - \phi)}}"
    assert (cis(phi) - cis(2 * psi)).latex() == r"e^{i \phi} - e^{2 i \psi}"
    assert (2 * ((1 + g) * ideal).project(h, 2)).latex() == (
        r"\left(g + 1\right)\, P + 2 \left(g + 1\right)\, {}_{2,0}\tilde{h}\, T"
        r" + \left(g + 1\right)\, {}_{4,0}\tilde{h}\, P^{*}"
    )


def test_the_printed_signal_has_the_right_value():
    """Read the LaTeX of d back term by term, and compare with the value of the signal."""
    c, A = Coeff("c"), Coeff("A", real=True)
    d = T + Re(P * cis(-(2 * psi + 4 * phi))) + Re((c + 3) * X * cis(phi - psi)) - A * Re(cis(4 * phi))
    a, b = 0.3, 1.1
    v = {"T": 1.3, "P": 0.4 - 0.9j, "X": -0.6 + 0.2j, "c": 0.4 - 0.3j, "A": 0.7}
    want = v["T"] + (v["P"] * np.exp(-1j * (2 * a + 4 * b))).real - v["A"] * np.cos(4 * b) + (
        (v["c"] + 3) * v["X"] * np.exp(1j * (b - a))).real
    text = d.latex()
    for old, new in ((r"\overline{c}", " cc "), ("P^{*}", " Pc "), ("X^{*}", " Xc "), (r"\left", ""), (r"\right", ""),
                     (r"\,", " "), (r"\psi", " a "), (r"\phi", " b ")):
        text = text.replace(old, new)
    text = re.sub(r"\\frac\{([^{}]*)\}\{(\d+)\}", r"((\1)/\2)", text)
    text = re.sub(r"e\^\{([^{}]*)\}", r"exp(\1)", text)
    text = re.sub(r"(?<=[\w)])\s+(?=[\w(])", "*", text).replace("exp*(", "exp(")
    names = {**v, "i": 1j, "a": a, "b": b, "exp": np.exp, **{k + "c": np.conj(v[k]) for k in "PXc"}}
    assert eval(text, {"__builtins__": {}}, names) == pytest.approx(want, rel=1e-12)


def test_average_of_a_simulated_tod(rng):
    """Compare with the average of d made sample by sample, with odd spins, the HWP angle, gains and angle offsets."""
    g, c = Coeff("g", real=True), Coeff("c")
    d = (1 + g) * (T + Re(P * cis(-2 * (psi + Delta)))) + Re(
        c * X * cis(-psi) + 0.3 * P * cis(-(2 * psi + 4 * phi - Delta)) + g * T * cis(-4 * phi)
    )
    values = {"g": 0.07, "c": 0.4 - 0.3j, "Delta": 0.2}
    sky = {"T": 1.3, "P": 0.4 - 0.9j, "X": -0.6 + 0.2j}
    a, b = rng.uniform(0, 2 * np.pi, (2, 11))
    e, (gv, cv, D) = (lambda x: np.exp(1j * x)), (values[k] for k in ("g", "c", "Delta"))
    tod = (1 + gv) * (sky["T"] + (sky["P"] * e(-2 * (a + D))).real) + (
        cv * sky["X"] * e(-a) + 0.3 * sky["P"] * e(-(2 * a + 4 * b - D)) + gv * sky["T"] * e(-4 * b)
    ).real
    for n, m in ((0, 0), (1, 0), (2, 0), (2, 4), (0, 4), (-1, 3)):
        got = 0
        expr = d.project(h, n, m)
        assert expr.spin == n
        for (scan, s, _), k in expr.terms.items():
            v = complex(k.subs({x: values[info[0]] for x, info in expr.symbols.items()}))
            for f in scan:
                mean = e(f.atom.spin * a + f.atom.m * b).mean()
                v *= mean.conj() if f.conj else mean
            got += v * (np.conj(sky[s.atom.name]) if s.conj else sky[s.atom.name])
        assert got == pytest.approx((tod * e(n * a + m * b)).mean(), abs=1e-13)
