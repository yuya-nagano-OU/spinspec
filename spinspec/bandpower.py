"""Recover the original C_ℓ from the C_ℓ of a masked map numerically (the MASTER method).

C_ℓ (or ℓ(ℓ+1)C_ℓ/2π) is taken to be constant within a bin b. This reduces M to a small matrix over bins, which is inverted:

    C̃_b = 1/n_b Σ_{ℓ∈b} f_ℓ C̃_ℓ,    M_bb' = 1/n_b Σ_{ℓ∈b} Σ_{ℓ'∈b'} f_ℓ M_ℓℓ' / f_ℓ',    Ĉ_b = Σ_b' [M^{-1}]_bb' C̃_b'

f_ℓ is 1 or ℓ(ℓ+1)/2π, and n_b is the number of ℓ in the bin. Bins of width 1 are the same as recovering each ℓ.
"""

from __future__ import annotations

import numpy as np

from .numeric import CouplingSum, _evaluate

WORST = 1e5  # largest condition number; beyond it, leakage from outside the bins and rounding errors swamp the result


class Bins:
    """Bins in ℓ. `Bins([2, 10, 20])` has the two bins 2 ≤ ℓ < 10 and 10 ≤ ℓ < 20.

    With dl=True, D_ℓ = ℓ(ℓ+1)C_ℓ/2π is taken to be constant within a bin instead of C_ℓ, and values are returned as D_ℓ.
    """

    def __init__(self, edges, dl=False):
        self.edges, self.dl = np.asarray(edges), dl
        e = self.edges
        if e.ndim != 1 or e.size < 2 or e.dtype.kind not in "iu" or e[0] < 0 or (np.diff(e) < 1).any():
            raise ValueError(f"bin edges must be non-negative integers in increasing order: {edges!r}")
        if dl and e[0] == 0:
            raise ValueError("with dl=True, bins must start at ell = 1 or above")
        self.lmin, self.lmax = int(e[0]), int(e[-1]) - 1
        self.ell = (e[:-1] + e[1:] - 1) / 2  # bin centers

    def __len__(self):
        return len(self.edges) - 1

    def _factor(self):
        ell = np.arange(self.lmin, self.lmax + 1)
        return ell * (ell + 1) / (2 * np.pi) if self.dl else np.ones(ell.size)

    def _sum(self, x):
        return np.add.reduceat(x, self.edges[:-1] - self.lmin, axis=-1)

    def mean(self, cl):
        """The mean in each bin of an array that starts at ℓ = 0 (ℓ on the last axis)."""
        cl = np.asarray(cl)
        if cl.shape[-1] <= self.lmax:
            raise ValueError(f"C_ell is needed up to ell = {self.lmax} (got up to ell = {cl.shape[-1] - 1})")
        return self._sum(cl[..., self.lmin:self.lmax + 1] * self._factor()) / np.diff(self.edges)

    def matrix(self, M):
        """Reduce M[ℓ, ℓ'] to a matrix over bins."""
        return self._sum(self.mean(M.T).T[:, self.lmin:self.lmax + 1] / self._factor())


class MixingValues:
    """Values of the mixing matrix (the result of `MixingMatrix.evaluate_maps`).

    blocks   {("BB", "EE"): array M[ℓ, ℓ'], …}. ℓ and ℓ' run from 0 to the highest ℓ in use
    """

    def __init__(self, mixing, lmax, scan, names=None):
        """lmax is an integer or `Bins`. Given names, only the blocks solved together with those components are computed."""
        self.mixing, self.bins = mixing, lmax if isinstance(lmax, Bins) else None
        self.lmax = self.bins.lmax if self.bins else int(lmax)
        if self.lmax < (first := max(mixing.lmin(a) for a, _ in mixing.blocks)):
            raise ValueError(f"lmax must be {first} or larger: {lmax}")
        wanted = {b for a in names or [a for a, _ in mixing.blocks] for b in mixing.related(a)}
        self.blocks, sums, self._inverse = {}, {}, {}
        for (a, x), block in mixing.blocks.items():
            if a in wanted:
                cl = np.real(scan.cl(*block.scan))[: 2 * self.lmax + 1]  # ℓ1 only goes up to ℓ + ℓ'
                if len(cl) not in sums:
                    sums[len(cl)] = CouplingSum(len(cl) - 1, self.lmax, self.lmax)
                self.blocks[a, x] = _block(block, sums[len(cl)], cl)

    def _bins(self, name):
        lmin = self.mixing.lmin(name)
        if self.bins is None:
            return Bins(range(lmin, self.lmax + 2))
        if self.bins.lmin < lmin:
            raise ValueError(f"bins for {name} must start at ell = {lmin} or above (got ell = {self.bins.lmin})")
        return self.bins

    def binned(self, name):
        """The binned mixing matrix of the components solved with `name`: for "BB", one matrix with EE and then BB."""
        group, bins = self.mixing.related(name), self._bins(name)
        zero = np.zeros((self.lmax + 1,) * 2)
        return np.block([[bins.matrix(self.blocks.get((a, x), zero)) for x in group] for a in group])

    def condition(self, name) -> float:
        """Condition number of the matrix to invert. The larger it is, the more other bins and ℓ outside the bins matter."""
        return float(np.linalg.cond(self.binned(name)))

    def inverse(self, name):
        """The inverse of `binned(name)`."""
        group = tuple(self.mixing.related(name))
        if group not in self._inverse:
            size = self.condition(name)
            if not size < WORST:
                raise ValueError(f"the mixing matrix of {' and '.join(group)} cannot be inverted (condition number {size:.0e}): "
                                 "the mask is too small to separate neighboring ell. "
                                 f"{'Use wider bins' if self.bins else 'Use bins (Bins)'}")
            self._inverse[group] = np.linalg.inv(self.binned(name))
        return self._inverse[group]

    def decouple(self, cl) -> dict:
        """Recover the original C_ℓ from those of a masked map, {"EE": array, "BB": array, …} (starting at ℓ = 0).

        The arrays returned are per bin with Bins, and ℓ = 0 … lmax with an integer lmax. Pass EE and BB together.
        """
        out = {}
        for name in cl:
            if not any(name == a for a, _ in self.blocks):
                raise ValueError(f"{name!r} cannot be used; choose from {', '.join(dict.fromkeys(a for a, _ in self.blocks))}")
            group = tuple(self.mixing.related(name))
            if missing := [a for a in group if a not in cl]:
                raise ValueError(f"recovering {name} also needs {' and '.join(missing)}")
            if name in out:
                continue
            bins = self._bins(name)
            x = (self.inverse(name) @ np.concatenate([bins.mean(cl[a]) for a in group])).reshape(len(group), -1)
            if self.bins is None:
                x = np.pad(x, ((0, 0), (bins.lmin, 0)))
            out.update(zip(group, x))
        return {name: out[name] for name in cl}


def _block(block, coupling, cl):
    """Values of a `Block`. (-1)^{ℓ1+ℓ'+ℓ} is the same as flipping all signs in the lower row of one 3j symbol."""
    s, t = ((x.scan_spin, x.sky.spin) for x in (block.p, block.q))
    even, odd = float(block.even), float(block.odd)
    M = (even + odd) / 2 * coupling.matrix(cl, (s[0], t[0]), (s[1], t[1]))
    if even != odd:
        M = M + (even - odd) / 2 * coupling.matrix(cl, (s[0], -t[0]), (s[1], -t[1]))
    return M


def decoupled_values(decoupled, lmax, coeffs, sky, scan):
    """Values of Ĉ in `Decoupled`.

    Same steps as for an observed map: the C_ℓ of the masked map, with leakage from ℓ above those in use, times the inverse.
    """
    name = decoupled.name
    M = MixingValues(decoupled.mixing, lmax, scan, [name])
    M.inverse(name)  # if the matrix cannot be inverted, stop before the long calculation
    cl = {a: _evaluate(s, M.lmax, coeffs, sky, scan, "fast").real for a, s in decoupled.family.items()}
    return M.decouple(cl)[name]
