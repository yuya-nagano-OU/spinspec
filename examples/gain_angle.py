"""Theoretical power spectra for two detectors with gain mismatch and polarization angle errors.

    d_i = (1 + g_i) ( T + P/2 e^{-2i(ψ_i+Δ_i)} + P*/2 e^{+2i(ψ_i+Δ_i)} )

Once the signal d is written, the scan average P̂ = 2⟨d e^{2iψ}⟩ and C_ℓ follow automatically.
To solve a linear system for T, Q, U instead, see map_making.py.

    python examples/gain_angle.py            print the formulas
    python examples/gain_angle.py out.tex    write a LaTeX document
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latex_document import main  # noqa: E402
from spinspec import Coeff, Orientation, Sky, cis, conj, eb_spectra, pi, power_spectrum, psi  # noqa: E402

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
g = {i: Coeff("g", real=True, det=i) for i in (1, 2)}


def detector(i, angle, delta):
    """The signal d_i of detector i. `angle` is its orientation, and `delta` its polarization angle error."""
    axis = angle + delta
    return (1 + g[i]) * (T + P / 2 * cis(-2 * axis) + conj(P) / 2 * cis(2 * axis))


def orthogonal_pair():
    """The difference (d_1 - d_2)/2 of an orthogonal pair (ψ_2 = ψ_1 + 90°) with the same pointing and angle error."""
    delta = Coeff("Delta", real=True, latex=r"\Delta")
    d = (detector(1, psi, delta) - detector(2, psi + pi / 2, delta)) / 2
    return d, 2 * d.project(Orientation("h"), 2)


def two_detectors():
    """Two detectors with separate orientations and angle errors. P̂ is their average (with equal hits in every pixel)."""
    delta = {i: Coeff("Delta", real=True, latex=r"\Delta", det=i) for i in (1, 2)}
    d = [detector(i, psi, delta[i]) for i in (1, 2)]
    return d, sum(2 * x.project(Orientation("h", det=i), 2) for i, x in enumerate(d, 1)) / 2


CASES = {"Orthogonal pair": orthogonal_pair, "Two independent detectors": two_detectors}


def formulas():
    for title, build in CASES.items():
        d, model = build()
        for i, x in enumerate(d if isinstance(d, list) else [d], 1):
            yield title, (f"d_{i}" if isinstance(d, list) else "d") + " = " + x.latex()
        yield title, r"\hat{P} = " + model.latex()
        yield title, power_spectrum(model, label=r"\hat{P}\hat{P}").latex()
        for cl in eb_spectra(model).values():
            yield title, cl.latex(expand=True)


if __name__ == "__main__":
    main(formulas())
