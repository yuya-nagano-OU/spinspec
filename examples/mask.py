"""Theoretical power spectra for part of the sky (with a mask).

Multiply the finished maps by a `Mask` and pass them to `eb_spectra` to get C_ℓ of the masked maps.
`decouple()` multiplies by the inverse of the mixing matrix M and gives the formula for the recovered original C_ℓ.
For numerical values (`evaluate_maps` and `Bins`), see section 8 of tutorial.ipynb.

    python examples/mask.py            print the formulas
    python examples/mask.py out.tex    write a LaTeX document
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latex_document import main  # noqa: E402
from map_making import P, T, orthogonal_pair  # noqa: E402
from spinspec import Mask, eb_spectra, mixing_matrix  # noqa: E402

W = Mask("W")


def ideal():
    """A detector without errors. The mask only mixes E and B, so the original C_ℓ is recovered."""
    return eb_spectra(W * P, W * T)


def gain_mismatch():
    """An orthogonal pair with gain mismatch. With a mask, BB also has a term of first order in it, proportional to TE."""
    m = orthogonal_pair()
    return eb_spectra(W * m.P, W * m.T)


def formulas():
    for title, spectra in {"Ideal detector": ideal(), "Gain mismatch, orthogonal pair": gain_mismatch()}.items():
        for cl in spectra.values():
            yield title + ", masked maps", cl.compact().latex()
        restored = [cl.decouple() for cl in spectra.values()]
        for d in restored:
            yield title + ", decoupled", d.latex()
        residuals = {name: s.compact().latex() for d in restored for name, s in d.rest.items()}
        for text in residuals.values():
            yield title + ", residuals", text
    for text in mixing_matrix(W).definitions():
        yield "Mixing matrix", text
    m = orthogonal_pair()
    for text in m.definitions(m.T, m.P):
        yield "Scan fields", text


if __name__ == "__main__":
    main(formulas(), height=800)
