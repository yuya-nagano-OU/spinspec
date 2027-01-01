# spinspec

[日本語](README.ja.md)

**From a formula for the detector signal, spinspec derives the formula for the theoretical power spectrum C_ℓ.**

You write the signal d of a CMB detector, including its systematic errors, and choose how the map is made. spinspec then gives
C_ℓ^{TT}, C_ℓ^{EE}, C_ℓ^{BB}, … of the resulting map as a symbolic formula in the sky spectra, the scan and the Wigner 3j
symbols. You can read it as LaTeX, shorten it, cut it at an order, or evaluate it numerically.

- pointing offsets, gain and polarization angle errors, non-ideal half-wave plates (HWP) and HWP synchronous signals
- map-making by solving for T, Q, U in every pixel, with one or more detectors, or for the difference of a detector pair
- masks, mixing matrices and the recovery of the original C_ℓ, and cross-spectra of two maps
- new systematics are ordinary Python functions; the package itself does not need to change ([EXTENDING.md](EXTENDING.md))

The conventions are those of [SBM](https://github.com/yusuke-takase/SBM) 0.5 and healpy.

## Installation

spinspec needs Python 3.10 or later.

```bash
git clone https://github.com/yuya-nagano-OU/spinspec.git
cd spinspec
pip install .                 # formulas, and evaluation from harmonic coefficients
pip install ".[maps]"         # also evaluation from HEALPix maps (installs healpy)
```

## A first calculation: how much BB does a polarization angle error of 1° make?

The input sky has BB = 0, and EE = 1 at ℓ = 2, 3, 4.

```python
import numpy as np
from spinspec import Basis, Coeff, Orientation, Sky, cis, conj, eb_spectra, map_make, psi

T = Sky("T", 0, real=True)
P = Sky("P", 2)
delta = Coeff("delta", real=True, latex=r"\delta")

axis = psi + delta                             # the polarization axis is off by delta
d = T + P/2 * cis(-2*axis) + conj(P)/2 * cis(2*axis)    # the signal the detector sees
m = map_make((Orientation(), d), Basis.iqu())  # the analysis solves for T, Q, U
bb = eb_spectra(m.P)["BB"]                     # BB of the estimated polarization
print(bb.required_inputs())

ee = np.array([0., 0., 1., 1., 1.])
cl = bb.evaluate(lmax=4, coeffs={delta.name: np.deg2rad(1)}, sky={"EE": ee, "BB": 0 * ee})
print(cl.real)  # [0.  0.  0.00121797  0.00121797  0.00121797]
```

With only a constant angle error, P̂ = exp(−2iδ) P in every pixel where T, Q, U can be solved, so the scan drops out of the
formula. With the default EB = 0, the leakage into BB is sin²(2δ) × EE. `bb.latex()` shows the formula.

For your own model, start by changing `d` and the components to solve for (`Basis`).

| To find out | use |
|---|---|
| which scan fields h to prepare | `m.kernel_inputs()` |
| which maps, coefficients and sky C_ℓ the BB needs | `bb.required_inputs()` |
| the K in the formula, from maps of h | `K = m.kernels(h_maps, hits)` |
| the value of C_ℓ, from maps of the scan fields | `bb.evaluate_maps(lmax, coeffs=values, sky=sky, maps=K)` |
| whether a pixel agrees with a simulated TOD | `m.P.evaluate_pixel(coeffs=values, fields=fields)` ([example](EXTENDING.md#2-checking-a-new-systematic)) |

## Maps made by simple averaging

The result for the same signal depends on how the map is made. With simple averaging, for example, T can leak into polarization
even for an ideal detector.

```python
from spinspec import Coeff, Orientation, Sky, cis, conj, eb_spectra, power_spectrum, psi

T, P = Sky("T", spin=0, real=True), Sky("P", spin=2)
g = Coeff("g", real=True)

ideal = T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)
d = (1 + g) * ideal                          # detector signal
P_hat = 2 * d.project(Orientation("h"), 2)   # 2⟨d e^{2iψ}⟩ = (1+g)(P + 2 h_2 T + h_4 P*)

print(d.latex(), P_hat.latex(), sep="\n")
print(power_spectrum(P_hat).latex())                # a formula in C^{PP}, C^{TT} and so on
bb = eb_spectra(P_hat)["BB"]
print(bb.latex(expand=True))                       # only BB; expand writes it in TT, EE, BB, TE
print(bb.compact().latex())                        # the same formula in short, with E and B of the scan fields too
```

You can also write P_hat by hand, such as `P + g*h(2)*T`.

In Jupyter, an expression or spectrum at the end of a cell is shown as a formula.

- [examples/tutorial.ipynb](examples/tutorial.ipynb) goes through all features, including numerical values, a comparison with
  simulations, and masks.
- **[EXTENDING.md](EXTENDING.md) explains how to add systematics, sky components and output formats.** Most of them only need a
  function of your own.
- [examples/compare_sbm.ipynb](examples/compare_sbm.ipynb) compares maps and C_ℓ with SBM 0.5 on the same sky and scan, and has
  a table that translates between the two.

These scripts write their formulas to a LaTeX document:

```bash
python examples/gain_angle.py out.tex        # gain mismatch and polarization angle errors
python examples/pointing.py out.tex          # pointing offsets
python examples/map_making.py out.tex        # map-making that solves the matrix of h_n
python examples/hwp.py out.tex               # a non-ideal HWP
python examples/mask.py out.tex              # C_ℓ of a masked map, and the recovered C_ℓ
```

The snippets in the rest of this document assume the following.

```python
import numpy as np
from spinspec import *

T, P, h = Sky("T", 0, real=True), Sky("P", 2), Orientation("h")
Delta = Coeff("Delta", real=True, latex=r"\Delta")
```

## The signal d

The definition is that of `SignalModel` in SBM 0.5: d = Σ S̃_{n,m} e^{-i(nψ+mφ)}. There are two equivalent ways to write it.

```python
axis = psi + Delta
T + P/2 * cis(-2*axis) + conj(P)/2 * cis(2*axis)                # as a formula
SignalModel({(0, 0): T, (2, 0): phase(-2, Delta) * P / 2})      # by components; conjugates are filled in
```

| Code | Meaning |
|---|---|
| `psi`, `phi` | detector orientation ψ and HWP angle φ, used as in `2*psi + 4*phi + Delta` |
| `cis(x)` | e^{ix} |
| `Re(x)` | real part (x + x*)/2. `Re(P*cis(-2*psi))` is short for the two terms with P/2 and conj(P)/2 above |
| `d.project(h, n, m=0)` | ⟨d e^{i(nψ+mφ)}⟩ = Σ h_{n-n', m-m'} S̃_{n',m'} |
| `cos(x)`, `sin(x)` | as in `cos(4*phi + Delta)`; x must contain `psi` or `phi` |
| `h.rotate(angle)` | h of a detector oriented at ψ + angle (h_n → e^{i n angle} h_n) |
| `d.rotate(angle)` | the same signal with ψ + angle as the new ψ. Use it together with `h.rotate(angle)` |

- `d.latex()` puts each component next to its conjugate: T + ½ P e^{-2iψ} + ½ P* e^{2iψ}
- The average for T̂ is `d.project(h)`, and that for polarization `2 * d.project(h, 2)`. To solve for T, Q, U, use `map_make` below
- It is an error if component (n, m) does not have spin n, or if the signal is not real (for example, if a conjugate term is missing)
- Write 90° as `pi/2` with the `pi` of spinspec. With `numpy.pi`, formulas do not simplify well
- [examples/gain_angle.py](examples/gain_angle.py) has the difference of an orthogonal pair, and averages over separate detectors
- Gains and offsets that change with time cannot be written (coefficients are constants)

## Pointing offsets

`d.displace(rho, direction, order=1)` is the signal of a detector whose beam center is offset by rho [rad].

```python
rho, chi = Coeff("rho", real=True, latex=r"\rho"), Coeff("chi", real=True, latex=r"\chi")
ideal = T + P/2 * cis(-2*psi) + conj(P)/2 * cis(2*psi)

d = ideal.displace(rho, psi + chi)               # an offset fixed in the focal plane
P_hat = 2 * d.project(Orientation("h"), 2)       # P + 2 h_2 T + h_4 P* - ρ e^{-iχ} h_1 ðT - …

hwp = T + P/2 * cis(-(2*psi + 4*phi)) + conj(P)/2 * cis(2*psi + 4*phi)
hwp.displace(rho, psi + phi + chi)               # an offset that rotates with the HWP (a wedge)
```

It is the following series, up to `order`. Instead of `displace`, you can also write the derivatives by hand, as shown below.

    d → Σ_k (1/k!) [-(ρ/2)(e^{-iα} ð + e^{iα} ð̄)]^k d,    α = ψ + χ

- Like ψ, the direction α runs from e_θ (south) to e_φ (east). So χ is measured from the polarization axis set by `cis(-2*psi)`
- The detector moves straight on the sphere (along a great circle), together with its polarization axis
- **With order=1, the ρ² terms of C_ℓ are incomplete**: products of a zeroth-order and a second-order term are missing. To get
  ρ² right, use order=2 and drop the incomplete ρ³ and ρ⁴ terms with `truncate(2, rho)` (see "Cutting a formula at an order").
  Where the zeroth-order term vanishes, as in the leakage of T in an orthogonal pair, order=1 is complete up to ρ²
- A pair of ð and ð̄ turns into a polynomial in ℓ(ℓ+1): `eth_bar(eth(T))` is -ℓ(ℓ+1) T
- Apply ð to the sky field before multiplying by a scan field: `h(1)*eth(T)`
- [examples/pointing.py](examples/pointing.py) has the difference of an orthogonal pair, and an HWP

### Derivatives by hand

`eth(x)` (ð x) and `eth_bar(x)` (ð̄ x) act on any sky field. Add the result to d like any other term; it works in `project`,
`map_make`, `power_spectrum`, `eb_spectra` and numerical evaluation.

```python
c = Coeff("c")                                                        # a complex coefficient
d = ideal + c/2 * eth(T) * cis(-psi) + conj(c)/2 * eth_bar(T) * cis(psi)
map_make((h, d), Basis.iqu()).P                                       # P + c K_{2,1} ðT + c* K_{2,-1} ð̄T

u = rho * phase(-1, chi)                                              # they also act on a whole signal
ideal - u/2 * eth(ideal) * cis(-psi) - conj(u)/2 * eth_bar(ideal) * cis(psi)    # equals ideal.displace(rho, psi + chi)
```

- Match the spin of the term with the multiple of ψ: a field of spin n goes with `cis(-n*psi)`. Anything else is an error

| Field | T | ð T | ð̄ T | P | ð P | ð̄ P | P* | ð P* | ð̄ P* |
|---|---|---|---|---|---|---|---|---|---|
| Spin | 0 | 1 | -1 | 2 | 3 | 1 | -2 | -1 | -3 |

- The signal is real, so add the conjugate term as well. Conjugation swaps ð and ð̄: (ð P)* = ð̄ P*
- `by_hand` in [examples/pointing.py](examples/pointing.py) writes an offset term by term

**Relation to coordinate derivatives.** With D_θ = ∂_θ and D_φ = ∂_φ/sinθ (the two that healpy's `alm2map_der1` returns), on a
field of spin s

    ð = -(D_θ + i D_φ - s cotθ),    ð̄ = -(D_θ - i D_φ + s cotθ)

The derivative in the direction α is D_α = cosα D_θ + sinα D_φ = -(e^{-iα} ð + e^{iα} ð̄)/2, so in Q and U, a first-order offset is

    d + ρ [ D_α T + (D_α Q - 2 cotθ sinα U) cos 2ψ + (D_α U + 2 cotθ sinα Q) sin 2ψ ]

This form is convenient for building d from maps of differentiated Q and U. For the formula of C_ℓ, use ð: quantities like D_θ Q
depend on the coordinates, have no definite spin and come with cotθ terms, so they do not lead to 3j symbols.
**If you write it in Q and U without the cotθ terms, the error grows toward the poles.**

## Map-making

`map_make` returns the T̂ and P̂ of a least-squares fit of T, Q, U in every pixel. It solves the same matrix as `map_make` in SBM 0.5.

```python
d = ideal.displace(rho, psi + chi)
m = map_make((h, d), Basis.iqu())
print(m.T.latex(), m.P.latex(), sep="\n")        # P̂ = P - ρ e^{-iχ} K_{2,1} ðT - …
print(*m.definitions(m.P), sep="\n")             # K_{2,1} etc. in terms of h_n
print(power_spectrum(m.P).latex())
```

The scan enters through a single kind of scan field, K_{n,n'}.

    Ŝ_n = Σ_i Σ_{n'} K^{(i)}_{n,n'} S̃^{(i)}_{n'},    K^{(i)}_{n,n'} = Σ_k [H^{-1}]_{n,k} (N_i/N) h^{(i)}_{k-n'}
    H_{k,k'} = Σ_i (N_i/N) h^{(i)}_{k-k'},    T̂ = Ŝ_0,    P̂ = 2 Ŝ_2

K_{n,n'} says how much of the signal component n' enters the solved component n, and has spin n - n'. Between solved components,
Σ_i K^{(i)}_{n,n'} is 1 (n = n') or 0, so a detector without offsets or errors simply gives P̂ = P.

| Code | Meaning |
|---|---|
| `Basis.iqu()`, `Basis.qu()` | solve for T, Q, U (3×3), or only Q, U (2×2). With an HWP, use `Basis.iqu(hwp=True)`; polarization is then (2, 4) |
| `map_make(…, difference=True)` | solve for the difference (d_1 - d_2)/2 of an orthogonal pair (see "Differencing or solving together") |
| `Basis.iqu().extend([(1, 0), (3, 0)])` | solve for other components too; the result is `m.component(1)` |
| `m.definitions(expr)` | LaTeX definitions of the K in an expression: formulas in h_n up to 3×3, and an inverse matrix beyond |
| `m.kernel_inputs()` | what K needs, for all solved components: the scan fields `.h`, the detectors whose hits are required `.hits` (even if empty, pass hits when some pixels are unobserved), and the rotation coefficients `.coeffs` |
| `m.kernels(h_maps, hits)` | values of K in every pixel; NaN where there are no hits or the matrix cannot be solved |

For several detectors, pass a list of (h, d). **Each d is written with ψ measured from the polarization axis of its own detector**
(as in SBM).

```python
g1, g2 = Coeff("g", real=True, det=1), Coeff("g", real=True, det=2)
map_make([(h, (1 + g1)*ideal), (h.rotate(pi/2), (1 + g2)*ideal)], Basis.iqu())   # an orthogonal pair
h1, h2 = Orientation("h", det=1), Orientation("h", det=2)
map_make([(h1, (1 + g1)*ideal), (h2, (1 + g2)*ideal)], Basis.iqu())              # two that scan separately
```

- For a detector rotated by 90°, an offset fixed in the focal plane is measured from its own axis: `psi + chi - pi/2`
- For detectors that scan separately, the hit fraction w^{(i)} = N_i/N enters K. It may differ from pixel to pixel.
  Detectors that share a rotated `h` are taken to have the same hits
- At first order, a pointing offset only leaks through n = ±1, ±3. Solve for those as well, and T̂ = T and P̂ = P (to first order in ρ)
- All samples have equal noise weight
- Always pass the hits to `kernels`, even for one detector. SBM and others set h = 0 in unobserved pixels. From h alone, such a
  pixel looks like one with perfectly uniform orientations, and is treated as free of leakage. Without hits, there is a warning
  if every h in use is exactly 0 in some of the pixels
- See "Cross-spectra of two maps" for two maps. If they are solved differently, name their K with `map_make(…, name="L")`

### Differencing or solving together

The size of the matrix (`Basis`) and whether to difference the detectors (`difference`) are separate choices. The data are written
in the same way.

```python
pair = [(h, (1 + g1)*ideal), (h.rotate(pi/2), (1 + g2)*ideal)]   # an orthogonal pair; each d along its own axis
map_make(pair, Basis.qu(), difference=True)                      # solve (d_1 - d_2)/2 for Q, U: ordinary pair differencing
map_make(pair, Basis.iqu())                                      # solve both detectors together for T, Q, U
```

Leakage of T into P̂ for a gain mismatch g_1 - g_2:

| Data | `Basis.iqu()` (3×3) | `Basis.qu()` (2×2) |
|---|---|---|
| one detector | none | **all of 2 K_{2,0} T** |
| difference of an orthogonal pair (`difference=True`) | none; instead T̂ = (g_1 - g_2) T/2 | (g_1 - g_2) K_{2,0} T |
| orthogonal pair solved together | same as the 2×2 difference | same as the 2×2 difference |

- `difference=True` rewrites the second signal along the axis of the first before subtracting. The result is `m.signals[0]`
- Only two detectors that scan with the same `h`, oriented 90° apart, can be differenced. Anything else is an error
- Section 5 of [examples/tutorial.ipynb](examples/tutorial.ipynb) has a runnable example
- If you solve the difference for T, Q, U, then T̂ is not a temperature map but the leakage of T left in the difference
- Solving together gives the same P̂ as the 2×2 difference only when solving for T, Q, U or Q, U. With (1, 0) etc. the maps differ
- There is a warning if T is not solved for and does not cancel between the detectors, as for one detector with `Basis.qu()`.
  If you want to keep T, ignore it. Leakage caused by errors, such as a gain mismatch of a few percent, gives no warning
- The documentation of `Basis.qu` in SBM says "2×2 for pair difference", but like here, the matrix itself does not difference
  anything. In SBM too, you pass a differenced signal (such as `sky_signal(…, pair_difference=True)`)

### Values of K

Before making a scan, `m.kernel_inputs().h` tells you the names and (n, m) of the maps you need. For an orthogonal pair with a gain
mismatch, it is `{"h(2,0)": (2, 0), "h(4,0)": (4, 0)}`. It includes the components needed for the matrix, besides those of the signal.
For detectors that share a scan, the maps can be taken from an SBM file:

```python
import sbm

H = sbm.HMaps.load("h_maps_det_xxx.h5")
needed = m.kernel_inputs()
h_maps = {name: H.h(n, k) for name, (n, k) in needed.h.items()}
K = m.kernels(h_maps, hits=H.hits)
```

## HWP

`Mueller` takes the Mueller matrix of the HWP and gives the signal d of a detector behind it. Elements you leave out keep their ideal
values.

```python
eps, q = Coeff("eps", real=True, latex=r"\epsilon"), Coeff("q", real=True, latex=r"\varphi")
M = Mueller(QI=eps*cos(2*phi + q), UI=eps*sin(2*phi + q))     # leakage of T into polarization
d = M.signal(T, P)                                            # T + ½ε e^{-iϕ} T e^{-4iφ} + ½P e^{-i(2ψ+4φ)} + 2 conjugates
m = map_make((h, d), Basis.iqu(hwp=True))                     # P̂ = P + ε e^{-iϕ} K_{(2,4),(0,4)} T + …
```

The signal is the same as in litebird_sim and `hwp_mueller` of SBM: d = (1, cos 2ξ, sin 2ξ)·R(φ)ᵀ M R(φ)·R(ψ) (T, Q, U)ᵀ.
Signals that do not depend on the sky are possible too (see "HWP synchronous signals").

| Element (constant in HWP coordinates) | Signal component S̃_{n,m} (ξ = 0) | (n, m) | If the element varies as e^{ikφ} |
|---|---|---|---|
| m_II | m_II T | (0, 0) | (0, k) |
| b = (m_QQ - m_UU)/2 + i(m_UQ + m_QU)/2 | ½ b* P | (2, 4) | (2, 4+k) |
| a = (m_QQ + m_UU)/2 + i(m_UQ - m_QU)/2 | ½ a P | (2, 0) | (2, -k) |
| c = m_QI + i m_UI | ½ c* T | (0, 2) | (0, 2+k) |
| κ = m_IQ + i m_IU | ½ κ* P | (2, 2) | (2, 2+k) |

- An element can contain numbers, real coefficients, `cos(k*phi + …)` and `sin(k*phi + …)`. m_XY is the fraction of the incoming Y
  that ends up in the outgoing X
- Elements are in coordinates that rotate with the HWP. For coordinates fixed to the telescope, use `Mueller(…, frame="telescope")`;
  the leakage above is then `4*phi`
- A detector with polarization angle ξ is `M.signal(T, P, xi)`. For `map_make`, rewrite it along its own axis. Behind an HWP, the sign of
  the angle is reversed: `(h.rotate(-xi), M.signal(T, P, xi).rotate(-xi))`
- Write a constant angle error as `phi + Delta`, and a gain that varies with the HWP as `(1 + g*cos(4*phi))*d`.
  For angle errors that vary with φ, see "Angle errors that vary with φ"

### HWP synchronous signals

Add a sky-independent signal to d, or give it as `I`, `Q`, `U` of `Mueller` (the signal leaving the HWP).

```python
A = Coeff("A", real=True)
xi = Coeff("xi", real=True, latex=r"\xi")
M.signal(T, P) + A*cos(4*phi + q)                             # unpolarized, the same for every detector
Mueller(Q=A).signal(T, P, xi)                                 # polarized emission of the HWP: adds A cos(2φ - 2ξ)
M.signal(T + Coeff("T0", real=True), P)                       # leakage of the mean sky temperature T0
```

`Mueller(Q=A)` is `add_2f` of litebird_sim, and `I`, `Q`, `U` together are `hwp_synchronous_signal` of SBM.

- A sky-independent term becomes a fixed map set by the scan. It enters C_ℓ as A² C_ℓ^{K,K}, without a sum over 3j symbols
- Its product with the sky does not appear in the expected C_ℓ, since the sky has zero mean. In a single observation, it is scatter around 0
- A uniform term, such as a constant added to d, only appears at ℓ = 0 of T̂T̂, as 4π δ_{ℓ0}
- If you also solve for (0, k), as in `Basis.iqu(hwp=True).extend([(0, 4)])`, a signal at kφ vanishes from the maps exactly
- If an orthogonal pair with the same scan is solved together, an unpolarized 2f signal vanishes from P̂, and a polarized one remains
- The amplitude must not change with time
- **Do not use `fast_hwp=True` (below) for a 2f signal.** It sets the 2f terms to exactly 0, but the actual leakage of a strong signal
  is not negligible. Evaluate it with the h maps of your scan

### Angle errors that vary with φ

If the true HWP angle differs by δ(φ) from the angle φ used in the analysis (for example, from an off-center encoder), apply `shift_hwp`
to the signal d.

```python
a = Coeff("a", real=True)
d = (M.signal(T, P) + A*cos(2*phi)).shift_hwp(a*cos(2*phi + q))      # δ(φ) = a cos(2φ + ϕ) [rad]
map_make((h, d), Basis.iqu(hwp=True))
```

This is an expansion to first order in δ.

    d(ψ, φ + δ) → d + δ(φ) ∂_φ d,    the components of ∂_φ d are -i m S̃_{n,m}

- **Sign: true angle = φ + δ(φ).** φ is the angle used in the analysis, and also in h. If the measured angle is ε larger than the true one,
  δ = -ε
- `delta` is a sum of `cos(k*phi + …)` and `sin(k*phi + …)` with real coefficients and k ≥ 1. A constant (k = 0) is an error. For a constant
  error, write `phi + Delta` in place of `phi` in the signal, which needs no approximation (for `Mueller`, do so in the elements with
  `frame="telescope"`)
- It also works on signals with a non-ideal `Mueller`, synchronous signals or `displace`. Every φ in the original signal is taken to be the
  true angle, so apply it **last**, after the other errors
- Errors that change with time, and terms of second order in δ, are not supported. For the polarization signal of an ideal HWP, the dropped
  terms are at most (4δ)²/2 times the signal (0.24% for δ = 1°)
- For a fast HWP, only components whose m is shifted by δ onto that of a solved component remain. With an ideal HWP, P leaks into T̂ for
  k = 4, and P* into P̂ for k = 8
- A 2f synchronous signal partly becomes 4f under an error with k = 2, and leaks into P̂. If the error is small, the leakage of the 2f
  signal itself can be larger, which the fast-HWP limit drops. Use h without that limit to compare them

**The δ² terms of C_ℓ are incomplete** (`complete_order(a)` is 1): products of second-order terms with the terms of T̂ and P̂ without δ are
missing. For an ideal HWP and `map_make`, only the following are missing. If the original BB is 0, the leakage from E to B is correct up
to δ².

| C_ℓ | Missing terms |
|---|---|
| T̂T̂ | none |
| ÊÊ, B̂B̂ | 2 Re κ C^{EE}, 2 Re κ C^{BB} |
| T̂Ê, T̂B̂ | Re κ C^{TE}, Im κ C^{TE} |
| ÊB̂ | Im κ (C^{EE} - C^{BB}) |

κ is the full-sky mean of the second-order coefficient of P in P̂ (the weakening of the polarization modulation). For a fast HWP it is
-8⟨δ²⟩, or -4a² for δ = a cos(kφ + ϕ). If leakage of T or a synchronous signal is in P̂ even without δ, its products with second-order terms
are missing too.

### The limit of a fast HWP

`Orientation("h", fast_hwp=True)` takes h = 0 for m ≠ 0 and gives a shorter formula.

```python
fast = Orientation("h", fast_hwp=True)
map_make((fast, d), Basis.iqu(hwp=True)).P                    # P + ε e^{-iϕ} h_{2,0} T
```

- It works in `project` and in `map_make`. A K that is just one h is left as h, and `kernels` returns the map of that h
- **The dropped terms are not zero; they are small in proportion to h with m ≠ 0.** Use the full formula if nothing else remains, or if the
  coefficients of the dropped terms are large

## Symbols

| Code | Meaning |
|---|---|
| `Sky(name, spin, real=False, latex=None, odd=None)` | a statistically isotropic sky field. See "Correlations of sky fields" for component names and `odd` |
| `Scan(name, spin, latex=None, m=0)` | a deterministic scan field |
| `Mask(name, latex=None)` | a mask on the map (a weight per pixel); a real scan field of spin 0 |
| `Orientation("h", det=1)` → `h(n, m)` | the scan average ⟨e^{i(nψ+mφ)}⟩. `h(-2)` is the conjugate of `h(2)`, and `h(0)` is 1. `fast_hwp=True` takes 0 for m ≠ 0 |
| `Coeff(name, real=False, det=None, ell=False)` | a constant. `det` is the detector number; `ell=True` makes it depend on ℓ |
| `phase(k, Delta)` | e^{ikΔ} (Δ is a real coefficient) |
| `conj(x)` | complex conjugate |
| `eth(x)`, `eth_bar(x)` | ð x and ð̄ x, for an expression of sky fields or a signal. They raise and lower the spin by 1 |
| `O(rho**2)` | the size of terms dropped from an expansion, to add to the signal (see "Cutting a formula at an order") |

- Multiply an ℓ-dependent coefficient onto the sky field before the scan field: `h(2)*(b*T)`
- Products of sky fields are an error. Terms without a sky field are fixed maps (see "HWP synchronous signals")

## Conventions

The signs are those of h_{n,m} in SBM 0.5 (`sbm.conventions`, since November 2026), litebird_sim, and `make_h_maps` of Falcons.jl.

| Quantity | Definition |
|---|---|
| signal | d = T + ½(P e^{-2iψ} + P* e^{2iψ}), P = Q + iU |
| scan field | h_{n,m} = ⟨e^{+i(nψ+mφ)}⟩. Its spin is n alone; m labels the HWP angle φ |
| coefficients | P: -(E+iB), P*: -(E-iB) (as in healpy) |
| spectrum | C_ℓ^{fg} = 1/(2ℓ+1) Σ_m ⟨f_ℓm g*_ℓm⟩ (no average for scan fields) |
| derivatives | ð: a factor √((ℓ-s)(ℓ+s+1)); ð̄: a factor -√((ℓ+s)(ℓ-s+1)). ð = -(∂_θ + i ∂_φ/sinθ - s cotθ) |
| offsets | the ρ, χ of `abs_pointing`, `hwp_wedge` and `diff_pointing` in SBM 0.5 (the formulas agree up to second order) |

Convert your maps of h to this h_{n,m}:

| Maps | Conversion |
|---|---|
| litebird_sim, `make_h_maps` of Falcons.jl, `sbm.HMaps.load` | none. In litebird_sim and Falcons.jl, (0, 0) is the hit count |
| `get_scanfield` of older Falcons.jl (the file has `h` and `toml/spin_n`) | complex conjugate |
| such an older file read with `sbm.HMaps.load_legacy` | `np.conj(H.h(n, -m))` |
| any h_{n,m} defined as ⟨e^{-i(nψ+mφ)}⟩ | complex conjugate. If ψ has an added π/2, see the second row of the next table |
| an HWP angle measured in the opposite sense (α of a TOD whose polarization rotates as ψ - 2α) | read (n, m) as (n, -m) |
| h_{n,m} of SBM up to 0.4 and Takase et al. (2024) | read (n, m) as (n, -m). If it came from an older Falcons.jl file, start from the values in the file and the rows above |

Tell old and new Falcons.jl apart by the name of the function (both have a version 1.0.2). Their default coordinates differ too: Galactic for
`make_h_maps`, ecliptic for `get_scanfield`. Use h in the same coordinates as your sky.

### The origin of ψ

In litebird_sim and Falcons.jl (old and new), ψ is the direction of the detector's +x axis, measured from east to north. Measured from south
to east, the +x axis is at ψ + π/2. The signal of litebird_sim, however, is d = T + Q cos 2ψ + U sin 2ψ with that same ψ. So its polarization
axis is not the +x axis, but the one perpendicular to it. Which to use depends on how your data (TOD) were made.

| Polarization axis in the TOD | h_{n,m} | Offset direction χ |
|---|---|---|
| at ψ (litebird_sim, SBM) | as it is | χ_fp + π/2 |
| along +x, at ψ + π/2 | multiply by i^n (h_2 changes sign, h_4 does not) | χ_fp |

χ_fp is the direction of the offset in the focal plane, from +x to +y (the beam points to +z). The maps of h do not include the detector's
polarization angle `pol_angle_rad`. For a detector without an HWP, use `h.rotate(pol_angle)` and subtract the angle from χ (with an HWP, see "HWP").
The derived formulas stay the same; only the numbers you put in change. For a detector without offsets or errors, P̂ = P either way.

Up to SBM 0.4, χ is defined differently too (χ of 0.4.2 is -χ - π/2 here, and the second detector of an orthogonal pair is measured differently).

## Correlations of sky fields

A sky field is a spin plus a response to T, E, B, so correlations are set once, between T, E and B. By default, only TB and EB, which have
different parity, are 0.

```python
P_hat = P + 2*h(2)*T
power_spectrum(P_hat, stats=SkyStats(nonzero=["TB", "EB"]))   # keep TB and EB
power_spectrum(P_hat, stats=SkyStats(zero=["TE"]))            # take TE as 0 too
```

Write a pair as `"TB"` if both names are single letters, and as `("B", "B_dust")` otherwise. Names that are not in the expression give a
warning, in case they are typos.

For fields other than `P`, the names of the components follow from the name of the field. Use them when you pass values, too.

```python
dust = Sky("P_dust", 2)                       # components E_dust and B_dust. Sky("X", 2) would have E_X and B_X
V = Sky("V", 0, real=True, odd=True)          # circular polarization: odd parity, uncorrelated with T and E
stats = SkyStats(zero=[(x, y) for x in "TEB" for y in ("E_dust", "B_dust")])     # CMB and foregrounds uncorrelated
```

Parity is set by `odd`, not by the name (only `T`, `E` and `B` mean what they say). By default, the B-like component is odd for a field with
spin, and a real field is even. See section 3 of [EXTENDING.md](EXTENDING.md).

## Cross-spectra of two maps

For maps of two frequencies or two groups of detectors, pass the second one as `other`.

```python
m1 = map_make((h1, (1 + g1)*ideal), Basis.iqu())
m2 = map_make((h2, ideal.displace(rho, psi + chi)), Basis.iqu(), name="L")
cl = eb_spectra(m1.P, m1.T, other=(m2.P, m2.T))       # TT, EE, BB, EB, BE, TE, ET, TB, BT
cl["BE"].compact()                                    # B of the first map and E of the second
```

- The first letter is the first map, and the second letter the second. In LaTeX, the second estimator and its F and G have a prime
- Short forms, masks (`eb_spectra(W1 * m1.P, other=W2 * m2.P)["BB"].decouple()`) and numerical values work as for one map
- If the two maps differ in scan or in solved components, name their K with `map_make(…, name="L")`. If they differ in scan, name h
  differently too, as in `Orientation("h", det=2)` (the same h means the same scan)

The spin of an estimator to split into E and B can be any positive integer, not only 2.

## Cutting a formula at an order

You can count orders in small quantities, such as a gain error and an offset, and keep the terms you need.

```python
g = Coeff("g", real=True)
d = (1 + g) * ideal.displace(rho, psi + chi, order=2)          # the offset expanded to second order
BB = eb_spectra(map_make((h, d), Basis.iqu()).P)["BB"]         # 73 terms, including incomplete ones of order 3 and above

BB.complete_order(rho, g)              # 2: the formula is complete at least up to this order
BB.truncate(2, rho, g)                 # only the terms up to order 2: 43 terms
BB.order(1, rho, g)                    # only the terms of exactly order 1: 2 g C_ℓ^BB
BB.truncate(2, rho).truncate(1, g)     # cut each quantity at its own order
```

- The order is the sum of the powers of the quantities you pass. Above, ρ², ρg and g² are all of order 2. Coefficients such as e^{iΔ} are
  expanded around Δ = 0
- The result is an ordinary C_ℓ, so `latex`, `compact`, `terms` and `evaluate_maps` work on it. For a masked map, cut first:
  `BB.truncate(2, rho).decouple()`
- It works on map formulas too: `m.P.order(1, rho, g)`, `m.P.truncate(1, rho, g)`
- `displace` and `shift_hwp` record in the signal the sizes of the terms they drop. `complete_order` assumes that those multiply the
  lowest-order term of the other estimator. If the dropped terms happen to have no effect, the formula may be complete to a higher order. It is
  `inf` if nothing was dropped
- Asking for an order that is not complete gives a warning. For `displace`, use a larger `order`
- **If you expand a signal by hand, add the size of the dropped terms**: `d = ideal + … + O(rho**2)`. It changes neither the value nor the
  formula. Without it, nothing is assumed to have been dropped
- The end of section 5 of [examples/tutorial.ipynb](examples/tutorial.ipynb) has a runnable example
- Quantities in the definition of K (the Δ of `h.rotate(Delta)`) are not counted. K stays unexpanded, so the error of `truncate` is still beyond
  the order of the cut. `order` is then an error, because a single order cannot be extracted

## The short form of C_ℓ

`compact()` rewrites a result of `eb_spectra` in a shorter form.

```python
eps, A, q1, q2 = (Coeff(x, real=True) for x in ("eps", "A", "q1", "q2"))
M = Mueller(QI=eps*cos(2*phi + q1), UI=eps*sin(2*phi + q1))
m = map_make((h, M.signal(T, P) + A*cos(4*phi + q2)), Basis.iqu(hwp=True))
BB = eb_spectra(m.P)["BB"].compact()
print(BB.latex(), *BB.definitions(), sep="\n")       # in Jupyter, BB alone shows the formula and the definitions
```

For this HWP with leakage ε of T and a 4f synchronous signal A (one detector), B̂B̂ shrinks from 13 terms to 3:

    C_ℓ^BB + ε² Σ_{ℓ1 ℓ2} (2ℓ1+1)(2ℓ2+1)/4π (ℓ1 ℓ2 ℓ; -2 0 2)² { C_ℓ1^BB[F_T]  ℓ1+ℓ2+ℓ even } C_ℓ2^TT + A² C_ℓ^BB[F_0]
                                                               { C_ℓ1^EE[F_T]  odd        }
    F_T = e^{iϕ1} K_{(2,4),(0,-4)} + e^{-iϕ1} K_{(2,4),(0,4)}

- `F_S` is the scan field that multiplies the sky field S in P̂, and `G_S` the one in T̂ (T̂ = Σ_S Re[G_S S]). S = 0 is the sky-independent part.
  Real factors common to the coefficients are pulled out. A single scan field is not renamed, and appears as `K_{2,0}`
- `C^{XY}[A, B]` is the spectrum of component X of A and component Y of B; if only one is given, A = B. E and B are defined as in healpy,
  A_ℓm = -(E + iB)_ℓm. For a field of spin 0, E is the real part and B the imaginary part
- If the spin of a scan field is negative, E and B of its conjugate `F_S^{*}` are used
- See "Masks" for how masks are written
- ℓ-dependent coefficients must be real (`real=True`)

To get the terms as data rather than LaTeX, use `eb_spectra(m.P)["BB"].terms` (section 6 of [EXTENDING.md](EXTENDING.md)). For values, use
`evaluate_maps` (see "Numerical values"); it uses the long form, which has the same value. To look at the map of F, or its E and B:

```python
import healpy as hp

F = BB.fields["F_{T}"].evaluate_pixel(coeffs={"q1": 0.3}, fields=K)    # K from m.kernels(…)
E, B = hp.map2alm_spin([F.real, F.imag], 2)            # C^{EE}[F_T] and C^{BB}[F_T] are hp.alm2cl(E) and hp.alm2cl(B)
```

The form is shorter when several scan fields multiply the same sky field. For a pointing offset (first order, one detector), B̂B̂ goes from 43 terms
to 22, which is still long. ÊB̂ keeps its 21 terms and even gets longer in characters.

## Masks

To use only part of the sky, multiply the finished maps by a `Mask` before taking C_ℓ. It may be 0 and 1, or have smooth edges.

```python
W = Mask("W")
cl = eb_spectra(W * m.P, W * m.T)        # C_ℓ of the masked map. T̂ may have a different Mask
cl["BB"].compact()                       # the short form

BB = cl["BB"].decouple()                 # the recovered original C_ℓ. Use decouple on cl["BB"], not on its compact form
print(BB.latex(), *BB.definitions(), sep="\n")

mixing_matrix(W).definitions()           # only the mixing matrix M; definitions("BB") gives the part for EE and BB
```

[examples/mask.py](examples/mask.py) prints such formulas, and section 8 of [examples/tutorial.ipynb](examples/tutorial.ipynb) compares values with
simulations.

The C_ℓ of a masked map splits into terms that only contain W, and a remainder D. The terms with W alone are the original C_ℓ times a mixing matrix
M. Multiplying both sides by the inverse of M gives

    Ĉ_ℓ^BB = (the uncoupled terms without a mask) + Σ_ℓ' ( [M^{-1}]^{BB,EE}_ℓℓ' D_ℓ'^{ÊÊ} + [M^{-1}]^{BB,BB}_ℓℓ' D_ℓ'^{B̂B̂} )

    M^{BB,BB}_ℓℓ' = (2ℓ'+1)/4π Σ_ℓ1 (2ℓ1+1) (ℓ1 ℓ' ℓ; 0 -2 2)² C_ℓ1^{WW}    only terms with ℓ1+ℓ'+ℓ even
    M^{BB,EE}_ℓℓ' = the same                                              only odd terms (leakage from E to B)

- For a detector without errors, D = 0 and Ĉ^BB = C^BB
- The formula for M is read off from `eb_spectra` of the ideal maps W P and W T
- `BB.rest["BB"].latex()` is the long form of `D_ℓ`. Components with D = 0 are not in `rest`
- In the short form, the only component of a mask is W itself, so it is written C^{WW}, not C^{EE}[W]. C^{WE}[F] is the spectrum of W and the E
  component of F
- Terms with only a mask are not merged with other scan fields
- **A mask brings back terms that vanish on the full sky**: products of a scan field of nonzero spin and a uniform term. For a gain mismatch in an
  orthogonal pair, for example, B̂B̂ gets a term of first order in g^{(1)} - g^{(2)}, proportional to TE. Recovering the original C_ℓ does not
  remove it
- M extends to ℓ' = ∞, and its inverse in the formula is formal. For values, cut it at the ℓ in use or bin it (see "Values of the recovered C_ℓ")
- Discarding part of the TOD is not a mask; it belongs in h (make h from the samples you keep)

## Numerical values

First look at `needed = bb.required_inputs()` for `bb = eb_spectra(m.P)["BB"]`. It lists what is left after simplification. For an orthogonal
pair with a gain mismatch, for example, BB needs TT and BB on the full sky, and also EE and TE with a mask (`eb_spectra(W * m.P)["BB"]`).

| Attribute | What to pass |
|---|---|
| `needed.coeffs` | names of constants; their values go into `coeffs` |
| `needed.ell_coeffs` | names of ℓ-dependent coefficients; arrays starting at ℓ = 0 go into the same `coeffs` |
| `needed.sky` | pairs of sky components. Use `("B", "B_dust")` as a key of `sky`; `"TE"` also works for single letters |
| `needed.maps` | names of K, h, masks etc.; the keys of `maps` in `evaluate_maps` and of `scan` in `evaluate`. Make the K maps with `m.kernels(h_maps, hits)`. For simply averaged maps, h itself appears, and its name `h(n,m)` tells you which (n, m) you need (`h[1](n,m)` for a numbered detector) |

Give `evaluate_maps` the K maps made from h, the mask, the coefficients and the sky C_ℓ. It returns the value of the formula as an array for
ℓ = 0 … lmax. In this example, `w` is the map of the mask, and `cl_tt` etc. are your sky C_ℓ as arrays starting at ℓ = 0.

```python
m = map_make((h, ideal.displace(rho, psi + chi)), Basis.iqu())
K = m.kernels(h_maps, hits=H.hits)     # h_maps as in "Values of K"
cl = eb_spectra(W * m.P, W * m.T)
coeffs, maps = {"rho": 1e-3, "chi": 0.1}, {"W": w, **K}
sky = {"TT": cl_tt, "EE": cl_ee, "BB": cl_bb, "TE": cl_te}
cl["BB"].evaluate_maps(lmax, coeffs, sky, maps).real

cl["BB"].decouple().rest["BB"].evaluate_maps(lmax, coeffs, sky, maps)      # only the remainder D
```

- Maps are HEALPix maps in RING order. This needs healpy (`pip install ".[maps]"`)
- **Where the mask is 0, K needs no value (it may be NaN).** A pixel with nonzero weight and no K is an error
- Pass the sky C_ℓ beyond lmax, because power also leaks in from higher ℓ2. The sum runs to the length you pass. If it stops right at lmax, values
  near the upper end are too low (for BB with a |b| > 20° mask and lmax = 128, 98% of the true value at ℓ = 100, and 74% at ℓ = 128)
- C_ℓ arrays used in coupled terms (sums over a mask or scan field) must have equal lengths. It is an error if one does not go beyond lmax or is
  shorter than the others in the formula. If BB is 0 everywhere but used with EE, pass `np.zeros_like(ee)`
- It is an error to pass a nonzero value for a pair that was taken as uncorrelated (EB and TB by default) if it affects the formula. To include EB,
  derive the formula with `eb_spectra(m.P, stats=SkyStats(nonzero=["EB"]))`. Where it has no effect, as in BB of a detector without errors, with or
  without a mask, passing it is fine
- Scan fields are expanded up to ℓ1 = 3 nside - 1 (change this with `lmax_scan`). As with any C_ℓ from a map, pixelization errors show up at ℓ close to
  nside
- The sums over ℓ1 and ℓ2 use products of correlation functions. They give the same value as the sums over 3j symbols, and are much faster (about 8 s
  for a formula with 56 terms at nside 512 and lmax 1000)
- `evaluate` takes coefficients h_ℓm instead of maps (for checks; slow with products of scan fields). `method="3j"` sums over 3j symbols by definition

### Values of the recovered C_ℓ

The result of `decouple()` also has `evaluate_maps`. It multiplies by the inverse of the mixing matrix and returns the recovered C_ℓ.

```python
BB = cl["BB"].decouple()
BB.evaluate_maps(300, coeffs, sky, maps)                       # each ℓ by itself: an array for ℓ = 0 … 300
bins = Bins([*range(2, 22), *range(22, 303, 10)], dl=True)     # bin edges: 2 ≤ ℓ < 3, …, 292 ≤ ℓ < 302
BB.evaluate_maps(bins, coeffs, sky, maps)                      # values per bin; bins.ell is the horizontal axis

M = mixing_matrix(W).evaluate_maps(bins, {"W": w})             # values of the mixing matrix
M.decouple({"EE": ee_map, "BB": bb_map})["BB"]                 # do the same to C_ℓ measured from your own map
M.blocks["BB", "EE"], M.condition("BB")                        # M[ℓ, ℓ'] and the condition number of the matrix to invert
mixing_matrix(W1, other=W2)                                    # for the cross-spectrum of maps with different masks
```

It takes the C_ℓ of the masked map and multiplies by the inverse of the mixing matrix for the ℓ in use. These are the steps of a real analysis (the
MASTER method, as in NaMaster), so the value is the mean of the C_ℓ you would get from that analysis.

- C_ℓ is taken to be constant within a bin. With `dl=True`, ℓ(ℓ+1)C_ℓ/2π is constant instead and is what is returned (like `is_Dell` in NaMaster)
- **With a small mask, neighboring ℓ cannot be separated, and the C_ℓ cannot be recovered for each ℓ.** A condition number above 10⁵ is an error; use
  wider bins. For a round mask, a rough width is 360° divided by its diameter in degrees
- **With wide bins, leakage from E remains in BB at low ℓ**, because EE is not constant within a bin. With a |b| > 20° mask and bins of width 10, BB in the
  first bin is 86 times the lensing BB (with `dl=True`; 248 times with `dl=False`). With width 1 at low ℓ, as above, it is recovered to 2%
- So compare the effect of a systematic not with the original sky C_ℓ, but with the value in the same bins with its coefficient set to 0
- **Near the upper end, leakage from above lmax remains** (from a few to tens of percent in the last few ℓ). Take lmax above the ℓ you will use, and pass the
  sky C_ℓ to even higher ℓ
- EE with BB, TT, EB, TE and TB are each solved separately. Only EE and BB mix, so pass them together to `M.decouple`
- Methods that reduce the extra scatter from E-to-B leakage (pure-B) are not included

## How formulas are derived, and where they apply

The formula at the top of `spectrum.py` is summed over all pairs of terms. A term without scan fields has H = 1, which leaves only ℓ1 = 0; this is why the
cross term of P and h_2 T vanishes. Terms that are complex conjugates of each other are joined into 2 Re[…].

It applies on the full sky or a masked sky, to signals linear in statistically isotropic sky fields (terms without a sky field may be added).
`examples/gain_angle.py` uses simple averages without solving a matrix; its formulas for two detectors assume the same number of hits in every pixel.
Otherwise, use `map_make`.

The C_ℓ from `map_make` contain the power spectrum of K. Since K involves divisions by h_n, it cannot be written with the spectra of h_n. For values, make maps of
K from maps of h_n with `m.kernels`, and pass them to `evaluate_maps`.

What spinspec cannot do is listed at the end of [EXTENDING.md](EXTENDING.md#what-is-not-possible).

## Tests

```bash
pip install -e ".[test]"
python -m pytest
```

Every formula is compared with a value found in an independent way:

- **Spectra:** direct integration on the sphere for random h_ℓm (ℓ ≤ 5), to a relative precision of 10⁻¹². That side (`tests/direct.py`) uses no 3j symbols and
  has its own spherical harmonics. The same holds for sky-independent terms (`tests/test_fixed_terms.py`) and for spins 1 and 3
- **Averages and map-making:** averages of a simulated TOD to 10⁻¹³, and least-squares fits of cos nψ and sin nψ to it to 10⁻¹¹, including detectors with
  different hits, orthogonal pairs and their difference, an HWP, and components other than T, Q, U
- **SBM 0.5.0** (master of December 18, 2026; `tests/test_sbm.py`): maps from the same sky and scan agree to rounding error for gain mismatch,
  polarization angle errors, pointing offsets, wedges (up to ρ²), a non-ideal HWP, HWP synchronous signals, several detectors and extra components. In four
  of these cases, the expected C_ℓ of the SBM maps also agrees with the derived formula
- **HWP:** a TOD made by applying the Mueller matrix directly, with all nine elements and I, Q, U varying at 1f, 2f and 4f (`tests/test_hwp.py`)
- **Expansions:** the error of a pointing offset falls as ρ^(order+1) against a detector that really moves on the sphere. The error of an HWP angle falls as δ²
  against an unexpanded TOD and against `hwp_angle_error` of SBM. The missing terms in the table above are checked as well (`tests/test_hwp_angle.py`)
- **Orders:** a cut formula agrees with the Taylor coefficients of the full one, and `complete_order` with higher-order signals (`tests/test_orders.py`)
- **LaTeX:** the output is read back (`tests/latex_value.py`) and evaluated, including `compact()`, masks and mixing matrices
- **Cross-spectra, mixing matrices and bins:** NaMaster (`tests/test_cross.py`, `tests/test_bandpower.py`)
- **The whole chain,** from simulated TOD through the map and mask to the recovered C_ℓ, agrees up to pixelization (within 10⁻³ of the largest value at nside 16)
- **The table on the origin of ψ:** a TOD made from focal plane attitudes (`tests/test_pointing_angles.py`)

Tests that need SBM or NaMaster are skipped if they are not installed. SBM has to come from GitHub, since `sbm` on PyPI is an unrelated package:
`pip install git+https://github.com/yusuke-takase/SBM.git`. NaMaster is `pymaster`.

## Related software

- [SBM](https://github.com/yusuke-takase/SBM) simulates maps with the same signal model numerically
- [Falcons.jl](https://github.com/yusuke-takase/Falcons.jl) and [litebird_sim](https://github.com/litebird/litebird_sim) make the maps of h_{n,m} from a scan
- [NaMaster](https://github.com/LSSTDESC/NaMaster) estimates C_ℓ from masked maps

## License and citation

spinspec is released under the [MIT License](LICENSE). If you use it in your work, please cite it as described in [CITATION.cff](CITATION.cff).
