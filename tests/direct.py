"""C_ℓ by direct integration over the sphere, using neither the formulas of the package nor 3j symbols.

For an isotropic sky, the coefficients a^X_lm (X = T, E, B) of different (l, m) are uncorrelated. So the average over skies
is exactly a sum of squares of K = ∫ sY*_LM H S, the response to each basis function.
The spherical harmonics are also made separately from the package, from Wigner small d matrices (by diagonalizing J_y).
"""

import numpy as np


def ylm_table(spin, L, theta, phi):
    """{(l, m): sY_lm}, with sY_lm = √((2l+1)/4π) (-1)^s d^l_{m,-s}(θ) e^{imφ}."""
    out = {}
    for l in range(abs(spin), L + 1):
        m = np.arange(-l, l + 1)
        up = np.diag(np.sqrt(l * (l + 1) - m[:-1] * (m[:-1] + 1)), -1)  # J+ (row m+1, column m)
        w, v = np.linalg.eigh((up - up.T) / 2j)
        w = np.round(w)
        d = np.einsum("ik,...k,k->...i", v, np.exp(-1j * theta[..., None] * w), v[l - spin].conj())
        for i in range(2 * l + 1):
            out[l, int(m[i])] = (
                np.sqrt((2 * l + 1) / (4 * np.pi)) * (-1) ** spin * d[..., i].real * np.exp(1j * m[i] * phi)
            )
    return out


class Sphere:
    def __init__(self, band):
        x, w = np.polynomial.legendre.leggauss(band + 1)
        n = 2 * band + 1
        self.theta, self.phi = np.meshgrid(np.arccos(x), 2 * np.pi * np.arange(n) / n, indexing="ij")
        self.w = np.repeat(w[:, None], n, 1) * 2 * np.pi / n
        self.tables = {}

    def y(self, spin, L):
        if (spin, L) not in self.tables:
            self.tables[spin, L] = ylm_table(spin, L, self.theta, self.phi)
        return self.tables[spin, L]

    def field(self, alm, spin):
        L = len(alm) - 1
        return sum(alm[l, L + m] * y for (l, m), y in self.y(spin, L).items())


def direct_cl(sphere, x, y, spins, lmax, sky, lsky):
    """x and y are sums of [(coefficient, scan field on the grid, spin of the sky field, {component: response (array)})]."""
    responses = []
    for terms, s in ((x, spins[0]), (y, spins[1])):
        out = {}  # {(L, M): {(component, l, m): coefficient}}
        for (L, M), ylm in sphere.y(s, lmax).items():
            row = out[L, M] = {}
            for c, H, spin, response in terms:
                for (l, m), basis in sphere.y(spin, lsky).items():
                    k = c * (sphere.w * ylm.conj() * H * basis).sum()
                    for comp, r in response.items():
                        row[comp, l, m] = row.get((comp, l, m), 0) + k * np.broadcast_to(r, lsky + 1)[l]
        responses.append(out)
    cl = np.zeros(lmax + 1, complex)
    for LM in responses[0].keys() & responses[1].keys():
        a, b = responses[0][LM], responses[1][LM]
        for (X, l, m), u in a.items():
            for Y in {k[0] for k in b}:
                c = sky.get(X + Y, sky.get(Y + X))
                if c is not None and (Y, l, m) in b:
                    cl[LM[0]] += u * np.conj(b[Y, l, m]) * c[l] / (2 * LM[0] + 1)
    return cl
