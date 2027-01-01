"""Theoretical power spectra for a rotating HWP with a non-ideal Mueller matrix.

From the Mueller matrix, and a sky-independent signal from the HWP, we get the detector signal d. The rest is as in the
other examples: pass it to `map_make` and `power_spectrum`.
`Orientation("h", fast_hwp=True)` gives the short formulas for a fast HWP (h = 0 for m ≠ 0).
For an HWP angle error that varies with φ, apply `shift_hwp` to the signal d (a first-order approximation).
`compact()` shortens a C_ℓ with many terms.

    python examples/hwp.py            print the formulas
    python examples/hwp.py out.tex    write a LaTeX document
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latex_document import main  # noqa: E402
from spinspec import Basis, Coeff, Mueller, Orientation, Sky, cos, eb_spectra, map_make, phi, pi, sin  # noqa: E402

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
h, fast = Orientation("h"), Orientation("h", fast_hwp=True)
basis = Basis.iqu(hwp=True)
g = {i: Coeff("g", real=True, det=i) for i in (1, 2)}


def constant():
    """A matrix whose elements are constant in HWP coordinates. All nine elements are symbols."""
    names = [x + y for x in "IQU" for y in "IQU"]
    return Mueller(**{x: Coeff("m_" + x, real=True, latex=f"m_{{{x}}}") for x in names})


def leak():
    """Leakage from T to polarization. It varies at 4f as seen from the telescope, and at 2f in HWP coordinates."""
    eps, q = Coeff("eps", real=True, latex=r"\epsilon"), Coeff("q", real=True, latex=r"\varphi")
    return Mueller(QI=eps * cos(2 * phi + q), UI=eps * sin(2 * phi + q))


def synchronous(k):
    """A sky-independent HWP synchronous signal A cos(kφ + ϕ)."""
    return Mueller(I=Coeff("A", real=True) * cos(k * phi + Coeff("q", real=True, latex=r"\varphi")))


def angle_error(k):
    """An HWP angle error δ(φ) = a cos(kφ + ϕ) that varies with φ. The true angle is φ + δ(φ)."""
    return Coeff("a", real=True) * cos(k * phi + Coeff("q", real=True, latex=r"\varphi"))


def pair(plate, h):
    """An orthogonal pair with gain mismatch. Behind an HWP, rewriting along the detector's own axis uses the angle -xi."""
    return map_make([(h.rotate(-xi), ((1 + g[i]) * plate.signal(T, P, xi)).rotate(-xi))
                     for i, xi in ((1, 0), (2, pi / 2))], basis)


def formulas():
    for title, plate in {
        "Mueller matrix that does not depend on the HWP angle": constant(),
        r"Leakage of $T$ at $4f$": leak(),
    }.items():
        d = plate.signal(T, P)
        yield title, "d = " + d.latex()
        exact, short = (map_make((x, d), basis) for x in (h, fast))
        yield title, r"\hat{T} = " + exact.T.latex()
        yield title, r"\hat{P} = " + exact.P.latex()
        if "4f" in title:
            for text in exact.definitions(exact.P):
                yield title, text
            BB = eb_spectra(exact.P)["BB"]
            yield title, BB.latex(expand=True)
            yield title + ", compact form", BB.compact().latex()
            for text in BB.compact().definitions():
                yield title + ", compact form", text
        yield title + " (fast rotation)", r"\hat{T} = " + short.T.latex()
        yield title + " (fast rotation)", r"\hat{P} = " + short.P.latex()
        yield title + " (fast rotation)", eb_spectra(short.P)["BB"].latex(expand=True)
    title = r"Orthogonal pair with gain mismatch and leakage at $4f$ (fast rotation)"
    yield title, r"\hat{P} = " + pair(leak(), fast).P.latex()

    title = "HWP synchronous signal at $2f$, which does not depend on the sky"
    d = synchronous(2).signal(T, P)
    m = map_make((h, d), basis)
    yield title, "d = " + d.latex()
    yield title, r"\hat{P} = " + m.P.latex()
    yield title, eb_spectra(m.P)["BB"].latex(expand=True)
    title = "HWP synchronous signal at $4f$ (fast rotation)"
    m = map_make((fast, synchronous(4).signal(T, P)), basis)
    yield title, r"\hat{P} = " + m.P.latex()
    yield title, eb_spectra(m.P)["BB"].latex(expand=True)
    title = "Emission of the plate, $m_Q = A$, seen by an orthogonal pair"
    d = Mueller(Q=Coeff("A", real=True))
    yield title, "d = " + d.signal(T, P, Coeff("xi", real=True, latex=r"\xi")).latex()
    yield title, r"\hat{P} = " + pair(d, h).P.latex()

    title = r"Angle error of an ideal plate, $\phi \to \phi + a \cos(k\phi + \varphi)$, to first order in $a$"
    ideal = Mueller().signal(T, P)
    yield title + ", $k = 2$", "d = " + ideal.shift_hwp(angle_error(2)).latex()
    yield title + ", $k = 2$", r"\hat{P} = " + map_make((h, ideal.shift_hwp(angle_error(2))), basis).P.latex()
    m = map_make((fast, ideal.shift_hwp(angle_error(4))), basis)
    yield title + ", $k = 4$ (fast rotation)", r"\hat{T} = " + m.T.latex()
    yield title + ", $k = 4$ (fast rotation)", r"\hat{P} = " + m.P.latex()
    m = map_make((fast, ideal.shift_hwp(angle_error(8))), basis)
    yield title + ", $k = 8$ (fast rotation)", r"\hat{P} = " + m.P.latex()
    yield title + ", $k = 8$ (fast rotation)", eb_spectra(m.P)["BB"].latex(expand=True)
    # The fast-HWP limit drops the leakage of the 2f signal itself (proportional to h with m ≠ 0), which is larger for small a
    title = r"Synchronous signal $A \cos 2\phi$ and angle error at $2f$ (fast rotation)"
    d = (ideal + Coeff("A", real=True) * cos(2 * phi)).shift_hwp(angle_error(2))
    m = map_make((fast, d), basis)
    yield title, r"\hat{P} = " + m.P.latex()
    yield title, eb_spectra(m.P)["BB"].latex(expand=True)


if __name__ == "__main__":
    main(formulas(), height=760)
