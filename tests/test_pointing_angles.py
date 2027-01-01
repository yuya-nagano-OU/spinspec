"""ψ of litebird_sim and Falcons.jl, directions on the focal plane, and signs of h maps: the basis of "Conventions" in the README.

Detector orientations are rotation matrices, and the beam direction and ψ follow from the formulas of litebird_sim. On the focal
plane, +z is the beam and +x the reference axis.
"""

import numpy as np
import pytest

from spinspec import Coeff, Orientation, Re, Sky, cis, psi
from test_eth import alm, at_points  # noqa: F401  (alm is a fixture)

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
rho, chi = Coeff("rho", real=True), Coeff("chi", real=True)


def Ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def Rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def pointing(R):
    """θ, φ, ψ. ψ is the orientation_angle of litebird_sim and Falcons.jl (the reference axis, from east to north)."""
    x, _, z = R.T
    th, ph = np.arccos(z[2]), np.arctan2(z[1], z[0])
    east = [-np.sin(ph), np.cos(ph), 0]
    north = [-np.cos(th) * np.cos(ph), -np.cos(th) * np.sin(ph), np.sin(th)]
    return th, ph, np.arctan2(x @ north, x @ east)


@pytest.mark.parametrize("axis", ["litebird_sim", "x axis"])
def test_h_maps_and_offsets_of_the_focal_plane(axis, alm, rng):  # noqa: F811
    """The average derived with h = ⟨e^{-inψ}⟩ of older Falcons.jl, after conversion, agrees with the TOD of an offset detector.

    litebird_sim: d = T + Q cos 2ψ + U sin 2ψ. ψ is used as it is.
    x axis:       the polarization axis is +x of the focal plane. Add π/2 to ψ.
    """
    extra = {"litebird_sim": 0, "x axis": np.pi / 2}[axis]
    theta, phi, towards = 1.1, 0.6, 0.7                       # towards: direction of the offset, from +x to +y of the focal plane
    detectors = [Rz(phi) @ Ry(theta) @ Rz(a) for a in rng.uniform(0, 2 * np.pi, 5)]
    angle = np.array([pointing(R)[2] for R in detectors])
    file = {n: np.exp(-1j * n * angle).mean() for n in range(8)}
    scan = {(n, 0): np.exp(1j * n * extra) * np.conj(file[n]) for n in file}
    values = {"chi": towards + np.pi / 2 - extra}
    model = (T + Re(P * cis(-2 * psi))).displace(rho, psi + chi, 2)

    error = {}
    for r in (0.02, 0.01):
        tod = []
        for R in detectors:
            th, ph, ps = pointing(R @ Rz(towards) @ Ry(r) @ Rz(-towards))
            t, p = (at_points(s, alm, np.array([th]), np.array([ph]))[0] for s in (T, P))
            tod.append(t.real + (p * np.exp(-2j * (ps + extra))).real)
        error[r] = 0
        for n in (0, 1, 2):
            got = at_points(model.project(h, n), alm, np.array([theta]), np.array([phi]), {"rho": r, **values}, scan)[0]
            error[r] += abs(got - (tod * np.exp(1j * n * (angle + extra))).mean())
    assert error[0.02] < 1e-3
    assert error[0.02] / error[0.01] == pytest.approx(8, rel=0.05)         # correct to second order: the rest is ρ³
