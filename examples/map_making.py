"""Theoretical power spectra for map-making that solves the matrix of h_n.

`map_make` takes pairs of a scan orientation h and a signal d, and gives the least-squares T̂ and P̂ as formulas.
The scan enters through a single kind of scan field, K_{n,n'}. Its definition is printed as a formula in h_n.

    python examples/map_making.py            print the formulas
    python examples/map_making.py out.tex    write a LaTeX document
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latex_document import main  # noqa: E402
from spinspec import (  # noqa: E402
    Basis, Coeff, Orientation, Sky, cis, conj, eb_spectra, map_make, pi, power_spectrum, psi,
)

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
ideal = T + P / 2 * cis(-2 * psi) + conj(P) / 2 * cis(2 * psi)
g = {i: Coeff("g", real=True, det=i) for i in (1, 2)}


def pointing(basis=Basis.iqu()):
    """One detector with a pointing offset."""
    rho, chi = Coeff("rho", real=True, latex=r"\rho"), Coeff("chi", real=True, latex=r"\chi")
    return map_make((Orientation("h"), ideal.displace(rho, psi + chi)), basis)


def orthogonal_pair():
    """An orthogonal pair with gain mismatch. The second signal uses its own axis ψ_2 = ψ_1 + 90°, and h is rotated too."""
    h = Orientation("h")
    return map_make([(h, (1 + g[1]) * ideal), (h.rotate(pi / 2), (1 + g[2]) * ideal)], Basis.iqu())


def two_detectors():
    """Two detectors with gain mismatch that scan separately. The hit fraction w^{(i)} may differ from pixel to pixel."""
    return map_make([(Orientation("h", det=i), (1 + g[i]) * ideal) for i in (1, 2)], Basis.iqu())


def formulas():
    for title, m in {
        "Pointing offset, one detector, solved for $T, Q, U$": pointing(),
        "Pointing offset, solved for $n = 0, 1, 2, 3$": pointing(Basis.iqu().extend([(1, 0), (3, 0)])),
        "Gain mismatch, orthogonal pair": orthogonal_pair(),
        "Gain mismatch, two detectors with independent scans": two_detectors(),
    }.items():
        yield title, r"\hat{T} = " + m.T.latex()
        yield title, r"\hat{P} = " + m.P.latex()
        for text in m.definitions(m.P):
            yield title, text
        yield title, power_spectrum(m.P, label=r"\hat{P}\hat{P}").latex()
        if "pair" in title:
            spectra = eb_spectra(m.P)
            for cl in spectra.values():
                yield title, cl.latex(expand=True)
            for cl in spectra.values():
                yield title + ", compact form", cl.compact().latex()


if __name__ == "__main__":
    main(formulas(), height=800)
