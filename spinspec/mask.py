"""The relation between the C_ℓ of a masked map and the original C_ℓ.

For a map W P̂ with a mask W, `eb_spectra` gives the C_ℓ directly if W is treated like any other scan field.
The terms with W alone are an isotropic field seen through a mask, so they have the form of a mixing matrix M:

    C_ℓ^{ÊÊ} = Σ_ℓ' ( M^{EE,EE}_ℓℓ' C_ℓ'^{EE} + M^{EE,BB}_ℓℓ' C_ℓ'^{BB} ) + D_ℓ^{ÊÊ}      (likewise for B̂B̂ etc.)

D is the rest, with scan fields other than the mask (K or h). Multiplying by the inverse of M recovers the original C_ℓ:

    Ĉ_ℓ^{BB} = (the uncoupled terms without a mask) + Σ_ℓ' [M^{-1}]_ℓℓ' D_ℓ'

M is not written separately: it is read off from `eb_spectra` of ideal maps W P and W T. As a formula, M extends to
ℓ' = ∞ and its inverse is formal. Numerically, it is cut at some ℓ and, if needed, binned (`spinspec.bandpower`).
"""

from __future__ import annotations

from .algebra import ONE, Expr, Sky, as_expr
from .compact import _scan_cl
from .render import _join, _signed, sky_cl, tidy
from .spectrum import PowerSpectrum, SkyStats, _eb_spectra, eb_spectra


class Block:
    """One block M^{XY,X'Y'}_{ℓℓ'} of the mixing matrix.

    even, odd   the factors inside Σ_ℓ1 when ℓ1+ℓ'+ℓ is even and when it is odd
    three_j     the lower rows of the two 3j symbols
    scan        the two masks (or products of masks) whose C_ℓ1 enters. Masks are real, so their order does not matter
    """

    def __init__(self, p, q, even, odd, scan):
        self.p, self.q, self.even, self.odd, self.scan = p, q, even, odd, scan
        self.three_j = tuple((-t.scan_spin, -t.sky.spin, t.spin) for t in (p, q))

    def latex(self) -> str:
        ja, jb = self.p.three_j, self.q.three_j
        total, where, sign = r"\ell_1+\ell'+\ell", "", ""
        only_even = any(j == (0, 0, 0) for j in self.three_j)  # the 3j symbol vanishes for an odd sum
        if self.even and self.odd:
            sign = "" if self.even == self.odd else rf"(-1)^{{{total}}}"
        elif not only_even:
            where = rf",\ {total}\ \text{{{'even' if self.even else 'odd'}}}"
        body = r"\, ".join(x for x in (
            rf"\frac{{2\ell'+1}}{{4\pi}} \sum_{{\ell_1{where}}} (2\ell_1+1)",
            ja + "^{2}" if ja == jb else ja + r"\, " + jb,
            sign,
            _scan_cl(self.p, self.q, self.p.mask, self.q.mask, r"\ell_1"),
        ) if x)
        return _join([_signed(tidy(self.even or self.odd), body.replace(r"\ell_2", r"\ell'"), {})])


class MixingMatrix:
    """The result of `mixing_matrix`. blocks is {("BB", "EE"): Block, …} (C_ℓ of the map first, original C_ℓ second).

    maps is (mask of P̂, mask of T̂, spin of P̂) for each map. Two maps give a cross-spectrum, where EB and BE differ.
    """

    def __init__(self, *maps):
        self.maps, self.cross = maps, len(maps) == 2
        fields = [(W * Sky("P", s), W_T * Sky("T", 0, real=True)) for W, W_T, s in maps]
        # Keep pairs of different parity as well, to get all blocks at once
        stats, other = SkyStats(nonzero=["TB", "EB"]), None
        if self.cross:  # name the second sky T', E', B' to separate C^{EB'} from C^{BE'}
            (W, W_T, s), stats = maps[1], SkyStats(nonzero=[(x, y + "'") for x in "TEB" for y in "TEB"])
            other = (W * Sky("P'", s, response={"E'": -1, "B'": -1j}), W_T * Sky("T'", 0, real=True))
        self.blocks = {}
        for name, spectrum in eb_spectra(*fields[0], stats, other).items():
            (_, p, q, (even, odd)), = spectrum.compact().parts
            masks = tuple(next(iter((W_T if x == "T" else W).terms))[0] for x, (W, W_T, _) in zip(name, (maps[0], maps[-1])))
            for pair in sorted({pair for part in (even, odd) for _, pair in part}, key=lambda k: k != tuple(name)):
                even_, odd_ = (sum(c for (_, xy), c in part.items() if xy == pair) for part in (even, odd))
                self.blocks[name, "".join(pair).replace("'", "")] = Block(p, q, even_, odd_, masks)

    def lmin(self, name) -> int:
        """The lowest ℓ with a nonzero value, set by the spins of the estimators."""
        return max(0 if x == "T" else s for x, (*_, s) in zip(name, (self.maps[0], self.maps[-1])))

    def shown(self, name) -> str:
        """LaTeX of a pair of components. With two maps, the second gets a prime."""
        return name + ("'" if self.cross else "")

    def related(self, name) -> list[str]:
        """The components solved together with `name`: ["EE", "BB"] for "BB"."""
        inputs = {x for a, x in self.blocks if a == name}
        return [a for a in dict.fromkeys(a for a, _ in self.blocks) if any((a, x) in self.blocks for x in inputs)]

    def definitions(self, *names) -> list[str]:
        """LaTeX of the blocks. Given names such as "BB", only the blocks solved together with them. Equal blocks are merged."""
        wanted = {b for a in names or [a for a, _ in self.blocks] for b in self.related(a)}
        same = {}
        for (a, x), block in self.blocks.items():
            if a in wanted:
                same.setdefault(block.latex(), []).append(rf"M_{{\ell \ell'}}^{{{self.shown(a)}, {self.shown(x)}}}")
        return [" = ".join([*names_, body]) for body, names_ in same.items()]

    def evaluate_maps(self, lmax, maps, **options):
        """Values of the mixing matrix (`spinspec.bandpower.MixingValues`). Masks are HEALPix maps. Needs healpy.

        lmax       the highest ℓ to use, or `Bins` (bins in ℓ)
        maps       {"W": map}
        options    lmax_scan and iterations, as in `evaluate_maps`
        """
        from .bandpower import MixingValues
        from .numeric import Maps, _by_name

        return MixingValues(self, lmax, Maps(_by_name(maps), **options))

    def _repr_latex_(self):
        return _gathered(self.definitions())


def mixing_matrix(W, W_T=None, other=None, spin=2) -> MixingMatrix:
    """The formula for the mixing matrix M of a map with mask W. Pass W_T if T̂ has a different mask.

    For the cross-spectrum of two maps, pass the other mask as `other` ((W2, W2_T) if T̂ has a different one).
    spin is the spin of the estimator that is split into E and B.
    """
    pairs = [(W, W_T)]
    if other is not None:
        pairs.append(tuple(other) if isinstance(other, (tuple, list)) else (other, None))
    maps = []
    for pol, temp in pairs:
        masks = [as_expr(pol), as_expr(pol if temp is None else temp)]
        for x in masks:
            parts = _split(x)
            if parts is None or parts[1] != 1:
                raise ValueError(f"a mask must be Mask(...) or a product of them: {x!r}")
        maps.append((*masks, spin))
    return MixingMatrix(*maps)


def _split(x: Expr) -> tuple[Expr, Expr] | None:
    """Split W x' into (W, x'), where W is the mask (or product of masks) common to all terms. None if there is none."""
    found = {tuple(f for f in scan if f.is_mask) for scan, *_ in x.terms}
    if len(found) != 1 or not (mask := found.pop()):
        return None
    rest = {(tuple(f for f in scan if not f.is_mask), sky, filt): c for (scan, sky, filt), c in x.terms.items()}
    return Expr({(mask, None, ONE): ONE}), Expr(rest, x.symbols)


class Decoupled:
    """The result of `PowerSpectrum.decouple()`: the formula that recovers the original C_ℓ.

    direct   the uncoupled terms without a mask, {(X, Y): coefficient}
    rest     the remainder D_ℓ, {"EE": PowerSpectrum, "BB": …}, without those that vanish. rest["BB"].latex() is the long form
    mixing   the `MixingMatrix`
    family   the C_ℓ of the masked map that are solved together, {"EE": PowerSpectrum, "BB": …}
    """

    def __init__(self, spectrum: PowerSpectrum):
        if spectrum.source is None or spectrum.rest:
            raise ValueError("decouple() only works on results of eb_spectra")
        self.name = spectrum.source.name
        self.symbols, self.stats, self.lmin, self.components = spectrum.symbols, spectrum.stats, spectrum.lmin, spectrum.components
        maps, bare = [], []
        for pol, temp in spectrum.source.maps:
            parts = [_split(x) for x in (pol, temp) if x is not None]
            if None in parts:
                raise ValueError("decouple() needs the whole map multiplied by one Mask: eb_spectra(W * m.P, W * m.T)")
            (W, pol_), (W_T, temp_) = parts if temp is not None else (*parts, (parts[0][0], None))
            maps.append((W, W_T, pol.spin))
            bare.append((pol_, temp_))
        self.mixing = MixingMatrix(*maps)
        self.direct = _eb_spectra(bare[0], bare[-1], self.stats, self.mixing.cross, spectrum.cuts)[self.name].direct
        self.family = {name: spectrum.family[name] for name in self.mixing.related(self.name)}
        self.rest = {}
        for name, s in self.family.items():
            pieces = [p for p in s.pieces if not _only_mask(p)]
            if pieces:
                self.rest[name] = PowerSpectrum(pieces, s.symbols, s.stats, s.components, s.label, None, s.lmin, s.source, True, s.cuts)

    def latex(self, multiline=True) -> str:
        """LaTeX of the recovered C_ℓ. See `definitions()` for D and M."""
        shown = self.mixing.shown
        items = [_signed(tidy(c), sky_cl(pair, self.components), self.symbols) for pair, c in self.direct.items()]
        terms = [rf"\left[ M^{{-1}} \right]_{{\ell \ell'}}^{{{shown(self.name)}, {shown(name)}}}\, " + s.head.replace(r"\ell", r"\ell'")
                 for name, s in self.rest.items()]
        if terms:
            body = " + ".join(terms)
            items.append((False, r"\sum_{\ell'} " + (rf"\left( {body} \right)" if len(terms) > 1 else body)))
        return _join(items, multiline, rf"\hat{{C}}_{{\ell}}^{{{shown(self.name)}}}")

    def definitions(self) -> list[str]:
        """LaTeX of the definitions: D (in short form), the F and G in it, and the mixing matrix M."""
        compact = [s.compact() for s in self.rest.values()]
        fields = dict.fromkeys(text for c in compact for text in c.definitions())
        return [*(c.latex() for c in compact), *fields, *self.mixing.definitions(self.name)]

    def evaluate_maps(self, lmax, coeffs=None, sky=None, maps=None, **options):
        """Values of the recovered C_ℓ (a real array): the C_ℓ of the masked map times the inverse of the matrix for ℓ ≤ lmax.

        lmax       an integer to recover each ℓ (returns ℓ = 0 … lmax), or `Bins` for values per bin
        coeffs, sky, maps, options   as in `PowerSpectrum.evaluate_maps`

        As in a real analysis, leakage from ℓ above lmax remains near the upper end. Take lmax above the ℓ you will use,
        and pass `sky` to even higher ℓ.
        """
        from .bandpower import decoupled_values
        from .numeric import Maps, _by_name

        return decoupled_values(self, lmax, coeffs or {}, sky or {}, Maps(_by_name(maps or {}), **options))

    def _repr_latex_(self):
        return _gathered([self.latex(), *self.definitions()])


def _only_mask(p) -> bool:
    """Is this a pair of terms where the sky fields only have a mask on them?"""
    return p.a.sky is not None and all(f.is_mask for f in (*p.a.scan, *p.b.scan))


def _gathered(lines):
    return r"$\displaystyle \begin{gathered} " + r" \\[1ex] ".join(lines) + r" \end{gathered}$"
