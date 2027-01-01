"""Cross spectra of two maps, and the split into E and B of estimators whose spin is not 2.

Values are compared with direct integration, without 3j symbols or the formulas of the package. Short forms and masked ones are
read back from their LaTeX.
"""

from itertools import product

import numpy as np
import pytest

from direct import direct_cl
from spinspec import (
    Basis, Bins, Mask, Sky, SkyStats, SpinError, conj, eb_spectra, eth, eth_bar, map_make, mixing_matrix, phase, pi,
    psi,
)
from test_compact import (
    A, R, U, V, VALUES, W, X4, Delta, P, T, by_hand, c, eps, g1, g2, h, ideal, random_scan, reader, rho, twice_real,
)
from test_eth import number, response
from test_mask import matrices, value
from test_numeric import LMAX

Td, Pd = Sky("T_dust", 0, real=True), Sky("P_dust", 2)
NAMES = ("T", "E", "B", "T_dust", "E_dust", "B_dust")
ALL = SkyStats(nonzero=[(x, y) for x, y in product(NAMES, NAMES) if x < y])
M1, M2 = Mask("M1"), Mask("M2")


# ---------------------------------------------------------------- estimators (P̂, T̂)


def dusty():
    """A map at another frequency, with another sky component. It also has a term that does not depend on the sky."""
    pol = phase(-2, Delta) * P + Pd + rho * U * eth(Td) + eps * X4 * conj(Pd) + c * V * P + A * U * U
    return pol, T + Td + R * Td + twice_real(c * U * U * conj(Pd)) + A * U * conj(U)


def spin_1():
    return c * eth(T) + U * T + eps * V * eth(T) + W * Pd + X4 * conj(eth(P)) + eps * eth_bar(P) + A * U, T + twice_real(W * eth(Td))


def spin_3():
    return eth(P) + rho * U * Pd + c * U * U * eth(T) + X4 * conj(eth(Td)), None


CASES = {
    "two maps": (by_hand, dusty), "spin 1": (spin_1, None), "spin 3": (spin_3, None),
    "spin 1 and 2": (spin_1, dusty), "spin 3 and 1": (spin_3, spin_1),
}


@pytest.fixture()
def full_sky(rng):
    """A sky in which every pair of components is nonzero."""
    return {x + y: rng.uniform(-1, 1, LMAX + 1) for x, y in product(NAMES, NAMES) if x <= y}


def build(case):
    first, second = CASES[case]
    return first(), second() if second else None


def direct_eb(sphere, first, second, grid, coeffs, sky, lmax):
    """{"EB": value, …}. E = -(Z + (-1)^s Z^c)/2 and B = i(Z - (-1)^s Z^c)/2, with a_ℓm of the estimator Z and its conjugate."""
    def terms(x):
        out = []
        for (scan, sky_, filt), k in x.terms.items():
            field = np.prod([np.conj(grid[f.name]) if f.conj else grid[f.name] for f in scan], axis=0) * np.ones_like(sphere.phi)
            if sky_ is not None:
                out.append((number(k, x, coeffs)[0], field, sky_.spin, response(sky_, filt, x, coeffs)))
            else:  # a term without the sky is added as one multiplied by a uniform "sky" of √4π
                out.append((number(k, x, coeffs)[0] * np.sqrt(4 * np.pi), field, 0, {"1": np.eye(LMAX + 1)[0]}))
        return out

    fields = []
    for pol, temp in (first, second):
        s, make = (-1) ** pol.spin, {}
        z, zc = (terms(pol), pol.spin), (terms(conj(pol)), -pol.spin)
        make["E"], make["B"] = [(-0.5, z), (-0.5 * s, zc)], [(0.5j, z), (-0.5j * s, zc)]
        if temp is not None:
            make["T"] = [(1, (terms(temp), 0))]
        fields.append(make)
    sky, out = {**sky, "11": np.eye(LMAX + 1)[0]}, {}
    for (x, a), (y, b) in product(fields[0].items(), fields[1].items()):
        out[x + y] = sum(p * np.conj(q) * direct_cl(sphere, u[0], v[0], (u[1], v[1]), lmax, sky, LMAX) for p, u in a for q, v in b)
        np.testing.assert_allclose(out[x + y].imag, 0, atol=1e-12)
    return {k: x.real for k, x in out.items()}


def with_latex(sky, components):
    """Make the sky C_ℓ available under the LaTeX names of the components too."""
    pairs = [(x, y) for x, y in product(components.values(), repeat=2) if x.name + y.name in sky]
    return {**sky, **{x.latex + y.latex: sky[x.name + y.name] for x, y in pairs}}


# ---------------------------------------------------------------- values


@pytest.mark.parametrize("case", CASES)
def test_value(case, sphere, random_alm, rng, full_sky):
    """The value of the formula, that of the LaTeX of the short form, and direct integration agree."""
    first, second = build(case)
    alm, grid, names = random_scan([*first, *(second or ())], sphere, random_alm)
    coeffs, lmax = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}, 3
    cl = eb_spectra(*first, ALL, second)
    assert set(cl) == ({"EE", "BB", "EB"} | ({"BE"} if second else set())
                       | ({"TT"} if first[1] is not None and (second or first)[1] is not None else set())
                       | ({"TE", "TB"} if first[1] is not None else set())
                       | ({"ET", "BT"} if second and second[1] is not None else set()))
    want = direct_eb(sphere, first, second or first, grid, coeffs, full_sky, lmax)
    for name, s in cl.items():
        got = s.evaluate(lmax, coeffs, full_sky, alm)
        size = np.abs(want[name][s.lmin:]).max()
        assert size > 1e-3, name
        np.testing.assert_allclose(got, np.where(np.arange(lmax + 1) < s.lmin, 0, want[name]), atol=1e-11 * size, err_msg=name)
        short = s.compact()
        f = reader(short.fields, sphere, grid, names, with_latex(full_sky, s.components), coeffs["b"]).read(short.latex())
        np.testing.assert_allclose(value(f, s.lmin, lmax), got, atol=1e-11 * size, err_msg=f"{name} compact")


@pytest.mark.filterwarnings("ignore:SkyStats")
def test_order_of_the_maps(random_alm, sphere, full_sky, rng):
    """EB = E1 B2 and BE = B1 E2. Swapping the maps swaps them. Two equal maps give the same values as one map."""
    a, b = by_hand(), dusty()
    alm, *_ = random_scan([*a, *b], sphere, random_alm)
    coeffs = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}
    values = lambda cl: {k: s.evaluate(3, coeffs, full_sky, alm).real for k, s in cl.items()}
    ab, ba, aa, auto = (values(eb_spectra(*x, ALL, y)) for x, y in ((a, b), (b, a), (a, a), (a, None)))  # unused names may warn
    for name in ab:
        np.testing.assert_allclose(ab[name], ba[name[::-1]], atol=1e-12)
        np.testing.assert_allclose(aa[name], auto[name if name in auto else name[::-1]], atol=1e-12)
    assert np.abs(ab["EB"] - ab["BE"]).max() > 1e-2


def test_two_frequencies():
    """Two frequencies with different polarization angle offsets. The scan is ideal, so there are only uncoupled terms."""
    m1, m2 = (map_make((h, ideal.rotate(-x)), Basis.iqu()) for x in (0, Delta))
    cl = eb_spectra(m1.P, m1.T, other=(m2.P, m2.T))
    assert cl["EB"].latex() == r"C_{\ell}^{\hat{E}\hat{B}'} = -\sin{\left(2 \Delta \right)}\, C_{\ell}^{E E}"
    assert cl["BE"].latex() == r"C_{\ell}^{\hat{B}\hat{E}'} = \sin{\left(2 \Delta \right)}\, C_{\ell}^{B B}"
    assert cl["TB"].latex() == r"C_{\ell}^{\hat{T}\hat{B}'} = -\sin{\left(2 \Delta \right)}\, C_{\ell}^{T E}"
    assert cl["ET"].latex() == r"C_{\ell}^{\hat{E}\hat{T}'} = C_{\ell}^{T E}" and not cl["BT"].direct
    # a map without T can be passed as P alone
    assert set(eb_spectra(m1.P, other=m2.P)) == {"EE", "BB", "EB", "BE"}


def test_names_of_the_scan_fields():
    """Scan fields of the second map get a '. For the same scan, K is the same. For different scans, equal names are an error."""
    m1, m2 = (map_make([(h, (1 + g) * ideal), (h.rotate(pi / 2), ideal)], Basis.iqu()) for g in (g1, g2))
    BB = eb_spectra(m1.P + eps * h(2) * T, other=m2.P + rho * h(2) * T)["BB"].compact()
    assert set(BB.fields) == {"F_{T}", "{F'}_{T}"} and r"\left[ F_{T},\, {F'}_{T} \right]" in BB.latex()
    assert eb_spectra(m1.P, other=m2.P)["BB"].pieces
    d, more = ideal.displace(rho, psi), Basis.iqu().extend([(4, 0)])
    with pytest.raises(ValueError, match="K2"):
        eb_spectra(map_make((h, d), Basis.iqu()).P, other=map_make((h, d), more).P)
    assert eb_spectra(map_make((h, d), Basis.iqu()).P, other=map_make((h, d), more, name="K2").P)["BB"].pieces


def test_errors():
    with pytest.raises(SpinError, match="only positive spin"):
        eb_spectra(conj(P))
    with pytest.raises(SpinError, match="only positive spin"):
        eb_spectra(P, other=T)
    with pytest.raises(ValueError, match="must be a real field"):
        eb_spectra(P, other=(P, V * T))


# ---------------------------------------------------------------- masks


MASKED = {"two maps": (by_hand, dusty), "spin 1": (spin_1, None), "spin 1 and 2": (spin_1, dusty)}


@pytest.mark.parametrize("case", MASKED)
def test_mixing_matrix_times_spectrum_plus_rest(case, sphere, random_alm, rng, full_sky):
    """C_ℓ of the masked maps = M × (uncoupled terms) + D, with M and D read back from the LaTeX output."""
    first, second = build(case)
    drop = lambda x: x if x is None else type(x)({k: v for k, v in x.terms.items() if len(k[0]) < 2}, x.symbols)  # two at most
    first = [None if x is None else M1 * drop(x) for x in first]
    second = second and [M2 * drop(x) for x in second]
    alm, grid, names = random_scan([*first, *(second or ())], sphere, random_alm)
    coeffs, lmax = {**VALUES, "b": rng.uniform(0.5, 1.5, LMAX + 1)}, 3
    cl = eb_spectra(*first, ALL, second)
    left = {name: s.evaluate(lmax, coeffs, full_sky, alm).real for name, s in cl.items()}
    front = lambda d: d.latex(multiline=False).split(r"\sum_{\ell'}")[0].rstrip().removesuffix("+")
    for name, s in cl.items():
        d, seen = s.decouple(), with_latex(full_sky, s.components)
        plain = [x.replace("'}", "}").replace("', ", ", ") if x.startswith("M") else x for x in d.definitions()]
        plain = [x.replace(r"\ell \ell}", r"\ell \ell'}") for x in plain]
        M = matrices(plain, reader({}, sphere, grid, names), lmax)
        assert {a for a, _ in M} == set(d.mixing.related(name))
        total = np.zeros(lmax + 1)
        if name in d.rest:
            short = d.rest[name].compact()
            total = value(reader(short.fields, sphere, grid, names, seen, coeffs["b"]).read(short.latex()), s.lmin, lmax)
        for (a, x), block in M.items():
            if a == name:
                f = reader({}, sphere, grid, names, seen, coeffs["b"]).read(front(cl[x].decouple()))
                total = total + block @ value(f, cl[x].lmin, LMAX)
        np.testing.assert_allclose(total, left[name], atol=1e-11 * np.abs(left[name]).max(), err_msg=name)


def test_cross_mixing_matrix_against_namaster(rng):
    """Two maps with different masks. Mixing matrices and values recovered in bins are compared with NaMaster."""
    hp, nmt = pytest.importorskip("healpy"), pytest.importorskip("pymaster")
    nside = 16
    x, _, z = hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))
    masks = {"M1": np.clip(3 * (z + 0.2), 0, 1), "M2": np.clip(3 * (x + 0.3), 0, 1)}
    bins = Bins([2, 3, 4, 8, 15, 22, 30, 38])
    options = {"lmax": bins.lmax, "lmax_mask": 3 * nside - 1, "n_iter": 3, "n_iter_mask": 3}
    maps = [{"T": nmt.NmtField(w, [t], **options), "P": nmt.NmtField(w, [q, u], **options)}
            for w, (t, q, u) in zip(masks.values(), rng.normal(size=(2, 3, masks["M1"].size)))]
    theirs = nmt.NmtBin.from_edges(bins.edges[:-1], bins.edges[1:])
    m = mixing_matrix(M1, other=M2)
    ours, by_ell, n = m.evaluate_maps(bins, masks), m.evaluate_maps(bins.lmax, masks), bins.lmax + 1
    for a, b, names in (("T", "T", ["TT"]), ("T", "P", ["TE", "TB"]), ("P", "T", ["ET", "BT"]), ("P", "P", ["EE", "EB", "BE", "BB"])):
        w = nmt.NmtWorkspace.from_fields(maps[0][a], maps[1][b], theirs)
        coupled = nmt.compute_coupled_cell(maps[0][a], maps[1][b])
        got = ours.decouple(dict(zip(names, coupled)))
        for name, want in zip(names, w.decouple_cell(coupled)):
            np.testing.assert_allclose(got[name], want, atol=1e-10 * np.abs(want).max(), err_msg=name)
        full = w.get_coupling_matrix().reshape(n, len(names), n, len(names))
        for i, j in product(range(len(names)), repeat=2):
            block = by_ell.blocks.get((names[i], names[j]), np.zeros((n, n)))
            np.testing.assert_allclose(block[2:, 2:], full[2:, i, 2:, j], atol=1e-11, err_msg=f"{names[i]} {names[j]}")


@pytest.mark.parametrize("spin", [1, 2])
def test_ideal_maps_give_back_the_sky(spin, rng):
    """Two maps without errors (with different skies and masks) give back the original cross spectra, with EB and BE distinct."""
    hp = pytest.importorskip("healpy")
    x, _, z = hp.pix2vec(16, np.arange(hp.nside2npix(16)))
    maps, top = {"M1": np.clip(3 * (z + 0.2), 0, 1), "M2": np.clip(3 * (x + 0.3), 0, 1)}, 20
    Z, Zd = Sky("P", spin), Sky("P_dust", spin)
    sky = {x + y: np.r_[np.zeros(spin), rng.uniform(-1, 1, top + 1 - spin)] for x, y in product(NAMES, NAMES) if x <= y}
    cl = eb_spectra(M1 * Z, M1 * T, ALL, other=(M2 * Zd, M2 * Td))
    assert len(cl) == 9
    for name, s in cl.items():
        want = sky.get(name + "_dust", sky.get(f"{name[1]}_dust{name[0]}"))
        got = s.decouple().evaluate_maps(top, {}, sky, maps)
        np.testing.assert_allclose(got, want, atol=1e-9, err_msg=name)
        assert s.decouple().rest == {}
