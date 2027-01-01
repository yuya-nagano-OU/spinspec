# Extending spinspec

How to add systematics, sky components, ways of making maps and output formats. For basic use, see [README.md](README.md).

**Most extensions are functions in your own files and do not change the package (`spinspec/`)** (sections 1–7). The package only has to change when
formulas get a new kind of term (section 8).

The code in this document runs from top to bottom. `tests/test_guide.py` runs all of it and checks the results stated here.

| To | use | Section |
|---|---|---|
| add a systematic | a function that takes a signal d and returns a signal | 1, 2 |
| add a sky field, such as foregrounds or circular polarization | `Sky(…, odd=…)`, `SkyStats` | 3 |
| keep a formula only up to the order you need | `O(…)`, `complete_order`, `truncate` | 1, README |
| change how the map is made | `Basis.extend`, `Scan`, or an estimator written by hand | 4 |
| take the cross-spectrum of two frequencies or groups of detectors | `eb_spectra(…, other=…)` | 5 |
| use a formula in a form other than LaTeX | `PowerSpectrum.terms` | 6 |
| evaluate it in your own way | `terms`, `compact().fields` | 7 |

```python
import numpy as np
from spinspec import (
    Basis, Coeff, Mask, O, Orientation, Scan, Sky, SkyStats, cis, conj, cos, eb_spectra, eth, map_make,
    mixing_matrix, phi, pi, psi,
)

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")

def detector(T, P):
    """The signal of a detector without errors."""
    return T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)

ideal = detector(T, P)
```

## 1. A new systematic

Write a systematic as **a function that takes a signal d and returns the signal with the error**. There is nothing to register. A beam with a
quadrupole distortion, for example:

```python
def quadrupole_beam(d, size, angle):
    """A beam with a quadrupole distortion fixed in the focal plane. `angle` is measured from the polarization axis."""
    x = size/2 * eth(eth(d)) * cis(-2*(psi + angle))
    return d + x + x.conj() + O(size**2)     # the size of the terms dropped from the expansion

e, chi = Coeff("e", real=True), Coeff("chi", real=True, latex=r"\chi")
m = map_make((h, quadrupole_beam(ideal, e, chi)), Basis.iqu())
print(m.P.latex())                           # P + e exp(-2iχ) ð²T + …: this leakage does not depend on the scan and mimics polarization
print(eb_spectra(m.P)["BB"].compact().latex())
```

`map_make`, `eb_spectra`, `compact`, `decouple` and numerical evaluation work as they are. There are three rules.

- **Match spins with multiples of ψ.** A field of spin n goes with `cis(-n*psi)`. `eth` raises the spin by one and `eth_bar` lowers it. A mismatch is
  an error, because such a signal would depend on the choice of coordinate axes
- **The signal is real.** Add the conjugate term too, as in `x + x.conj()` above. Leaving it out is an error
- **The signal is linear in the sky fields.** Expand in small quantities, and add the size of the dropped terms, as in `O(size**2)`. This does not change
  any value, but lets you find the order up to which C_ℓ is complete ("Cutting a formula at an order" in the README)

These functions can be combined. If the order matters, say so in the docstring.

```python
g = Coeff("g", real=True)
both = quadrupole_beam((1 + g) * ideal, e, chi)    # a distorted beam on a detector with a gain error

BB = eb_spectra(map_make((h, both), Basis.iqu()).P)["BB"]
print(BB.complete_order(e, g))                     # 1: the e² terms are incomplete
print(BB.truncate(1, e, g).latex())                # up to first order in e and g
```

If an error depends on a combination of detectors, write a function that returns the list for `map_make`. Each d is written along the polarization
axis of its own detector.

```python
def orthogonal_pair(d1, d2):
    return [(h, d1), (h.rotate(pi/2), d2)]

gain_difference = map_make(orthogonal_pair((1 + g) * ideal, ideal), Basis.iqu())
```

## 2. Checking a new systematic

Check signs and coefficients against **a simulated TOD made directly, without the formula**. A single pixel is enough. Here the gain of the detector
varies at 4f of the HWP.

```python
hwp = T + P/2 * cis(-(2*psi + 4*phi)) + conj(P)/2 * cis(2*psi + 4*phi)
m = map_make((h, (1 + g*cos(4*phi)) * hwp), Basis.iqu(hwp=True))

# a simulated TOD with random angles, and a least-squares fit of T, Q, U
rng = np.random.default_rng(1)
angle, plate = rng.uniform(0, 2*np.pi, (2, 100))                    # ψ and φ
t, q, u = 1.0, 0.3, -0.5
axes = np.stack([np.ones(100), np.cos(2*angle + 4*plate), np.sin(2*angle + 4*plate)], axis=1)
tod = (1 + 0.1*np.cos(4*plate)) * (axes @ [t, q, u])
t_hat, q_hat, u_hat = np.linalg.lstsq(axes, tod, rcond=None)[0]

# compute only the h that the formula needs, and compare in the same pixel
h_values = {name: np.mean(np.exp(1j*(n*angle + k*plate)))
            for name, (n, k) in m.kernel_inputs().h.items()}
fields = {"T": t, "P": q + 1j*u, **m.kernels(h_values)}
assert np.isclose(m.T.evaluate_pixel(coeffs={"g": 0.1}, fields=fields), t_hat)
assert np.isclose(m.P.evaluate_pixel(coeffs={"g": 0.1}, fields=fields), q_hat + 1j*u_hat)
```

- `evaluate_pixel` takes the values of sky and scan fields together in `fields`. With arrays, it computes many pixels at once. It cannot handle
  derivatives or ℓ-dependent coefficients
- `m.kernel_inputs()` lists what is needed to make the map, and `eb_spectra(m.P)["BB"].required_inputs()` what is needed for the value of BB
- Compare an expanded error with an unexpanded TOD: if it is right to first order, halving the error divides the difference by 4. This also checks the
  order you gave in O(…)
- For an error with derivatives, compute the sky at the detector directions directly from a_ℓm. See `at_points` in [tests/test_eth.py](tests/test_eth.py)
- Once the map formula is right, the tests of the package cover the step to C_ℓ

## 3. A new sky field

```python
dust = Sky("P_dust", 2)                      # components E_dust and B_dust; E_{dust} and B_{dust} in LaTeX
V = Sky("V", 0, real=True, odd=True)         # circular polarization: odd parity, so uncorrelated with T and E
```

The names of the components are used to set correlations (`SkyStats`) and as keys for values.

| Field | Names of the components |
|---|---|
| `Sky("P", 2)` | `E`, `B` |
| `Sky("P_dust", 2)` | `E_dust`, `B_dust` |
| `Sky("X", 2)` (neither `P` nor starting with `P_`) | `E_X`, `B_X` |
| `Sky("T_dust", 0, real=True)` | `T_dust` |

By default, components of equal parity are taken to be correlated. List those that are not, such as CMB and foregrounds, in `zero`.

```python
separate = SkyStats(zero=[(x, y) for x in "TEB" for y in ("E_dust", "B_dust")])
BB = eb_spectra(P + dust, stats=separate)["BB"]
print(BB.latex())                            # C^{BB} + C^{B_dust B_dust}

ones = np.ones(4)
total = BB.evaluate(3, {}, {("B", "B"): 2*ones, ("B_dust", "B_dust"): 5*ones}, {})
assert np.allclose(total[2:], 7)             # 0 for ℓ < 2
```

- A misspelled name gives a warning that the expression has no such component
- **The name does not set the parity** (except for `T`, `E` and `B`, which mean what they say). For a field with spin, the B-like component is odd. Where
  this is wrong, set `odd=True`, `odd=False` or `odd=["B_dust"]`
- Change the notation with `Sky("P_dust", 2, latex="P^{d}")`; the components are then `E^{d}` and `B^{d}`
- To choose the components yourself, use `response={"E_d": -1, "B_d": -1j}` (a_ℓm of the field = Σ response × a_ℓm of the component)

## 4. How the map is made

To solve for other components too, use `Basis.extend`.

```python
wide = map_make((h, ideal.displace(Coeff("rho", real=True), psi)), Basis.iqu().extend([(1, 0), (3, 0)]))
assert wide.P == P                           # at first order, an offset only leaks through n = 1, 3, so it vanishes
print(wide.component(1).latex())             # the n = 1 component that was solved for as well
```

For maps that are not made by least squares, write the estimator by hand with `Scan`, as long as it is a sum of "field set by the scan × sky field".
`eb_spectra` only needs formulas for P̂ and T̂; they need not come from `map_make`.

```python
X = Scan("X", 2)                             # a scan field of spin 2 that you compute yourself
cl = eb_spectra(P + X*T + Scan("Y", 4)*conj(P), T)
```

- The spin of a scan field is fixed by the whole product having the spin of P̂. Anything else is an error
- Pass the values to `evaluate_maps` as `{"X": map, "Y": map}`
- The spin of an estimator to split into E and B can be any positive integer, not only 2 (it is 1 for `eb_spectra(eth(T) + …)`)

## 5. Cross-spectra of two maps

Pass the second map as `other`: two frequencies, two groups of detectors, or two periods of observation.

```python
def at_frequency(gain, dust_level, name):
    """A map from an orthogonal pair with a gain mismatch. The foreground level depends on frequency."""
    d = detector(T, P + dust_level*dust)
    return map_make(orthogonal_pair((1 + gain) * d, d), Basis.iqu(), name=name)

m1 = at_frequency(Coeff("g1", real=True), Coeff("f1", real=True), "K")
m2 = at_frequency(Coeff("g2", real=True), Coeff("f2", real=True), "L")
cross = eb_spectra(m1.P, m1.T, separate, other=(m2.P, m2.T))
assert set(cross) == {"TT", "EE", "BB", "EB", "BE", "TE", "ET", "TB", "BT"}
print(cross["BB"].compact().latex())
```

- The first letter is the first map, and the second letter the second, so `EB` and `BE` differ. In LaTeX, quantities of the second map have a prime
- **If the two maps differ in scan or solved components, name their K differently with `map_make(…, name="L")`.** Forgetting this is an error
- **If they differ in scan, name h differently too, as in `Orientation("h", det=2)`.** The same h is taken to be the same scan, and this is not reported
- Each map can have its own mask: `eb_spectra(W1*m1.P, other=W2*m2.P)`. `decouple()` works as well, and `mixing_matrix(W1, other=W2)` gives the mixing
  matrix alone

## 6. The formula as data

`terms` is the list of terms of C_ℓ. **To write a formula in another format, use this rather than parsing LaTeX.**

```python
import json

def to_json(spectrum):
    """The derived formula as JSON."""
    rows = [{
        "kind": t.kind, "part": t.part, "coef": str(t.coef), "three_j": t.three_j,
        "scan": [[f.name + "*"*f.conj for f in product] for product in t.scan],
        "sky": {f"{x} {y}": str(weight) for (x, y), weight in (t.sky or {}).items()},
    } for t in spectrum.terms]
    return json.dumps(rows, ensure_ascii=False, indent=1)

print(to_json(eb_spectra(P + X*T)["BB"]))
```

| `t.` | Content |
|---|---|
| `kind` | `direct` (uncoupled), `mean` (times the full-sky mean of a scan field), `coupled` (a sum over 3j symbols), or `fixed` and `monopole` (independent of the sky) |
| `coef` | the coefficient, an ordinary SymPy expression |
| `part` | `"re"` to take the real part, `"im"` the imaginary part |
| `scan` | the scan fields: products of fields, as tuples of factors with `name`, `conj` and `spin` |
| `three_j` | the lower rows of the two 3j symbols |
| `sky` | {pair of sky components: weight, as a function of ℓ} |

`help(spinspec.terms.SpectrumTerm)` gives the value of each kind. Coefficients and weights are SymPy expressions, so `julia_code`, `fcode`, `ccode` etc.
of SymPy turn them into other languages. The symbol for ℓ is `spinspec.terms.ell`. An ℓ-dependent coefficient b becomes the function b(ell), so tell
SymPy its name, as in `julia_code(weight, user_functions={"b": "b"})`.

- `Expr.terms` holds the content of a map formula; `d.couples` and `d.component(n, m)` give the components of a signal
- For a masked map, `cl.terms` are the terms of its C_ℓ, and `cl.decouple().rest[…].terms` those of the remainder D
- `PowerSpectrum.pieces` is internal and may change

## 7. Your own numerical evaluation

`evaluate_maps` is normally enough. To repeat a calculation many times with different sky C_ℓ or scan fields, or to do it in another language, build it from
`terms`.

Weights can contain coefficients too (the second order of a pointing offset gives forms like (1 - ρ²ℓ(ℓ+1)/4)²), so put in values as for `coef`.

```python
from sympy.core.function import AppliedUndef
from spinspec.numeric import wigner3j
from spinspec.terms import ell

def number(expr, coeffs, l=0):
    """Value of coef, or of a weight at ℓ = l. An ℓ-dependent coefficient b appears as b(ell); pass an array starting at ℓ = 0."""
    values = {s: coeffs[s.name] for s in expr.free_symbols - {ell}}
    values |= {b: coeffs[b.func.__name__][l] for b in expr.atoms(AppliedUndef)}
    return complex(expr.subs({**values, ell: l}))

def coupled_term(t, coeffs, scan_cl, sky_cl, lmax):
    """Value of a term of kind "coupled". scan_cl is the array C_ℓ1^{AB}, and sky_cl is {pair of components: array}."""
    a, b = t.three_j
    total = np.zeros(lmax + 1, complex)
    for pair, weight in t.sky.items():
        for l2, S in enumerate(sky_cl[pair]):
            w = number(weight, coeffs, l2)
            for l1, A in enumerate(scan_cl):
                for l in range(lmax + 1):
                    three_j = wigner3j(l1, l2, l, *a) * wigner3j(l1, l2, l, *b)
                    total[l] += (2*l1 + 1)*(2*l2 + 1)/(4*np.pi) * three_j * A * w * S
    total = total * number(t.coef, coeffs)
    return {"": total, "re": total.real, "im": total.imag}[t.part]

leak = eb_spectra(g*X*T)["BB"]
terms = [t for t in leak.terms if t.scan[0] == t.scan[1]]
print(coupled_term(terms[0], {"g": 0.1}, np.ones(5), {("T", "T"): np.ones(4)}, 3))
```

`from_terms` in [tests/test_terms.py](tests/test_terms.py) adds up terms of every kind. Check your values against `evaluate`.

For the short formula with E and B of the scan fields, `cl.compact().fields` has {`"F_{T}"`: formula of the scan field} ("The short form of C_ℓ" in the
README).

## 8. Changing the package

Sections 1–7 do not cover new kinds of terms. First see whether your formula can be brought into the present normal form:

    expression = Σ coefficient × product of scan fields × sky field (ð^k S or ð̄^k S)
    C_ℓ        = Σ coefficient × spectrum or mean of scan fields × sky spectrum (× a sum over 3j symbols)

| File | Role |
|---|---|
| `algebra.py` | symbols (`Sky`, `Scan`, `Coeff`) and expressions `Expr`; spin checks, conjugation, ð |
| `signal_model.py` | the signal d (`SignalModel`), `psi`, `phi`, `project`, `displace`, `shift_hwp` |
| `hwp.py` | Mueller matrix → signal |
| `orders.py` | orders in small quantities: the record `O(…)` of dropped terms, splitting by order, complete orders |
| `map_making.py` | signal → formulas for P̂ and T̂; the scan fields K and their values |
| `spectrum.py` | two expressions → C_ℓ; correlations, the split into E and B. **The theoretical formula is only here** |
| `compact.py`, `mask.py` | C_ℓ → the short form, mixing matrices and the recovered C_ℓ |
| `render.py` | LaTeX |
| `terms.py` | C_ℓ → data for each term |
| `pixel.py` | expressions without derivatives or ℓ dependence → values per pixel, including what happens outside the mask |
| `numeric.py`, `bandpower.py` | C_ℓ → values, and values per bin |

    d ──map_make / project──> P̂, T̂ ──eb_spectra──> C_ℓ ──> latex / compact / decouple / terms / evaluate_maps

- **Make a new systematic a function, not part of the package** (section 1). Only what many people use should become a method of `SignalModel` or a file like
  `hwp.py`
- **A new kind of term in C_ℓ (`Piece.kind`)** needs changes in `render.py`, `compact.py`, `numeric.py` and `terms.py`, besides `spectrum.py`
- **Do not change the conventions.** Signs and factors follow SBM 0.5 and healpy ("Conventions" in the README). Convert other data when you read them
- An error message should say where the mistake is and how to fix it. Never approximate silently

### Adding tests

**Writing the same formula twice and comparing proves nothing.** Compare with a value found in a different way.

| Change | Compare with | Tools |
|---|---|---|
| signals, map formulas | a simulated TOD and least squares | `tests/test_map_making.py`, `tests/test_hwp.py`, `tests/test_sbm.py` |
| formulas for C_ℓ | direct integration on the sphere, without 3j symbols or formulas of the package | `direct_cl` in `tests/direct.py` |
| LaTeX | the value after reading the output back | `Reader` in `tests/latex_value.py` |
| formulas cut at an order | Taylor coefficients of the full formula in the size of the small quantities | `taylor` in `tests/test_orders.py` |
| data for each term | a value computed only from the documented formulas | `from_terms` in `tests/test_terms.py` |
| masks and bins | NaMaster | `tests/test_bandpower.py` |

Also check that you are not comparing 0 with 0 (the existing tests look at the size of the values as well).

```bash
pip install -e ".[test]"
python -m pytest                             # everything, a few minutes
python -m pytest tests/test_guide.py         # only the code in this document
```

## What is not possible

These do not fit the present normal form.

- Gains or offsets that change with time. Coefficients are constants; a dependence on the HWP angle φ is fine
- Products of sky fields (gravitational lensing, nonlinear response), and anisotropic skies (such as foregrounds whose level varies across the sky)
- Noise spectra
- Averages over scans. The scan is taken as given
- Splitting an estimator of spin 0 or negative spin into E and B with `eb_spectra`. For negative spin, pass its `conj`
