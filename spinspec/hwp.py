"""The signal of a detector behind a rotating HWP, from the Mueller matrix of the HWP.

    d = (1, cos 2ξ, sin 2ξ) · R(φ)^T [M(φ) R(φ) · R(ψ) (T, Q, U)^T + (m_I, m_Q, m_U)^T]

ψ is the detector orientation, φ the HWP angle, ξ the polarization angle of the detector, and R(a) the rotation that
multiplies Q + iU by e^{-2ia} (as in litebird_sim and hwp_mueller of SBM 0.5). (m_I, m_Q, m_U) is a signal that leaves the
HWP independently of the sky, such as its emission. In complex form

    d = m_I + m_II T + Re[κ* P e^{-2iψ}] + Re[e^{-2iξ} (s + c T + a P e^{-2iψ} + b P* e^{2iψ})]

    a = (m_QQ + m_UU)/2 + i(m_UQ - m_QU)/2        c = m_QI + i m_UI
    b = (m_QQ - m_UU)/2 + i(m_UQ + m_QU)/2        κ = m_IQ + i m_IU
    s = m_Q + i m_U

where the m are elements in telescope coordinates (R^T M R etc.). Starting from elements in HWP coordinates, a stays as it
is, b is multiplied by e^{4iφ}, and c, κ and s by e^{2iφ}.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from .algebra import as_expr, conj, phase
from .signal_model import Re, SignalModel, _function_of_phi, cis, cos, phi, psi, sin

FRAMES = ("hwp", "telescope")


@dataclass(frozen=True, eq=False)
class Mueller:
    """The Mueller matrix of the HWP, and a signal from the HWP that does not depend on the sky.

    XY is the fraction of the incoming Y that ends up in the outgoing X (I is T). I, Q, U are sky-independent outgoing signals.

        Mueller()                                          an ideal HWP
        Mueller(QQ=1 - q, UU=-(1 - q))                     elements not given keep their ideal values
        Mueller(QI=eps*cos(2*phi + a), UI=eps*sin(2*phi + a))
        Mueller(Q=A)                                       polarized emission of the HWP: adds A cos(2φ - 2ξ) to d

    An element is a number, a real coefficient, or a formula of these with cos(k*phi + …) and sin(k*phi + …).
    `frame` is the coordinate system of the elements. "hwp" rotates with the HWP; the ideal matrix is diag(1, 1, -1).
    "telescope" is fixed to the telescope; the ideal values are QQ = -UU = cos 4φ, QU = UQ = sin 4φ.
    """

    II: object = None
    IQ: object = None
    IU: object = None
    QI: object = None
    QQ: object = None
    QU: object = None
    UI: object = None
    UQ: object = None
    UU: object = None
    I: object = None
    Q: object = None
    U: object = None
    frame: str = "hwp"

    def __post_init__(self):
        if self.frame not in FRAMES:
            raise ValueError(f'frame must be "hwp" or "telescope" (got {self.frame!r})')
        ideal = {"II": 1, "QQ": 1, "UU": -1}
        if self.frame == "telescope":
            ideal = {"II": 1, "QQ": cos(4 * phi), "UU": -cos(4 * phi), "QU": sin(4 * phi), "UQ": sin(4 * phi)}
        for f in fields(self)[:-1]:
            x = getattr(self, f.name)
            x = ideal.get(f.name, 0) if x is None else x
            object.__setattr__(self, f.name, _function_of_phi(x, f"the Mueller element {f.name}"))

    def signal(self, T, P, xi=0) -> SignalModel:
        """The signal d of a detector with polarization angle xi. T and P are sky fields.

        ψ and xi are measured from the same axis of the telescope. To pass a detector with nonzero xi to `map_make`, rewrite
        it along its own axis as (h.rotate(-xi), d.rotate(-xi)): behind an HWP, polarization rotates as 2ψ + 4φ - 2ξ.
        """
        T, P, turn = as_expr(T), as_expr(P), phase(-2, xi)
        a = (self.QQ + self.UU) / 2 + 1j * (self.UQ - self.QU) / 2
        b = (self.QQ - self.UU) / 2 + 1j * (self.UQ + self.QU) / 2
        c = (self.QI + 1j * self.UI) * T + self.Q + 1j * self.U
        kappa = self.IQ + 1j * self.IU
        if self.frame == "hwp":
            b, c, kappa = b * cis(4 * phi), c * cis(2 * phi), kappa * cis(2 * phi)
        seen = c + a * P * cis(-2 * psi) + b * conj(P) * cis(2 * psi)
        return (self.I + self.II * T + Re(kappa.conj() * P * cis(-2 * psi)) + Re(turn * seen)).check()
