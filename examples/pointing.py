"""Theoretical power spectra for detectors with pointing offsets (to first order in the offset ρ).

The beam center of detector i is offset by ρ_i [rad] in the direction ψ + χ_i. χ is measured from the axis of detector 1.
Offsets are made with `displace`, or written by hand with the derivatives ð and ð̄ (`eth`, `eth_bar`) as in `by_hand`.

    python examples/pointing.py            print the formulas
    python examples/pointing.py out.tex    write a LaTeX document
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latex_document import main  # noqa: E402
from spinspec import (  # noqa: E402
    Coeff, Orientation, Sky, cis, conj, eb_spectra, eth, eth_bar, phase, phi, pi, power_spectrum, psi,
)

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
h = Orientation("h")


def ideal(angle, pol=P):
    """A signal without errors. Its polarization varies as e^{-2i angle}."""
    return T + pol / 2 * cis(-2 * angle) + conj(pol) / 2 * cis(2 * angle)


def offset(det=None):
    return (Coeff("rho", real=True, latex=r"\rho", det=det), Coeff("chi", real=True, latex=r"\chi", det=det))


def one_detector(order=1):
    """One detector."""
    rho, chi = offset()
    d = ideal(psi).displace(rho, psi + chi, order)
    return d, 2 * d.project(h, 2)


def by_hand():
    """The signal of one_detector, written with first derivatives of T and P. Each term may get a coefficient of its own."""
    rho, chi = offset()
    u = rho * phase(-1, chi)                                                    # ρ e^{-iχ}
    d = ideal(psi)
    d = d - u / 2 * eth(T) * cis(-psi) - conj(u) / 2 * eth_bar(T) * cis(psi)                       # derivatives of T
    d = d - u / 4 * eth(P) * cis(-3 * psi) - conj(u) / 4 * eth_bar(conj(P)) * cis(3 * psi)         # ð P and its conjugate
    d = d - conj(u) / 4 * eth_bar(P) * cis(-psi) - u / 4 * eth(conj(P)) * cis(psi)                 # ð̄ P and its conjugate
    return d, 2 * d.project(h, 2)


def with_hwp(order=1):
    """One detector with a rotating HWP. The offset is fixed in the focal plane (psi + phi + chi would rotate with the HWP)."""
    rho, chi = offset()
    d = ideal(psi + 2 * phi).displace(rho, psi + chi, order)
    return d, 2 * d.project(h, 2, 4)


def orthogonal_pair(order=1, pol=P):
    """The difference (d_1 - d_2)/2 of an orthogonal pair with separate offsets. pol = 0*P gives a sky with only T."""
    d = []
    for i, angle in ((1, psi), (2, psi + pi / 2)):
        rho, chi = offset(i)
        d.append(ideal(angle, pol).displace(rho, psi + chi, order))
    d = (d[0] - d[1]) / 2
    return d, 2 * d.project(h, 2)


def formulas():
    for title, (d, model) in {
        "One detector": one_detector(),
        "One detector with a rotating HWP": with_hwp(),
        "Orthogonal pair": orthogonal_pair(),
    }.items():
        yield title, "d = " + d.latex()
        yield title, r"\hat{P} = " + model.latex()
        if "HWP" not in title:
            yield title, power_spectrum(model, label=r"\hat{P}\hat{P}").latex()
    title = "Orthogonal pair, leakage from $T$ (sky with $P=0$)"
    d, model = orthogonal_pair(pol=0 * P)
    yield title, r"\hat{P} = " + model.latex()
    for cl in eb_spectra(model).values():
        yield title, cl.latex(expand=True)


if __name__ == "__main__":
    main(formulas(), height=520)
