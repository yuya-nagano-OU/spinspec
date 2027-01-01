"""Evaluate an expression pixel by pixel. Derivatives of sky fields and ℓ-dependent coefficients need harmonic space."""

import numpy as np


def scan_product(factors, fields):
    """A product of fields. Outside the mask, NaN or infinity in the other fields is not multiplied."""
    used = None
    for f in factors:
        if f.is_mask:
            nonzero = np.asarray(fields[f.name]) != 0
            used = nonzero if used is None else used & nonzero

    value = 1
    for f in factors:
        x = np.asarray(fields[f.name])
        if used is not None:
            x = np.where(used, x, 0)
        value = value * (np.conj(x) if f.conj else x)
    return value


def kernel_hint(factors, missing) -> str:
    """A hint for the error message when a missing field is a K, which happens if h was passed directly."""
    if any(f.atom.rule and f.name in missing for f in factors):
        return ". For the K maps, use the result m of map_make: m.kernels(h_maps, hits)"
    return ""


def evaluate_pixel(expr, coeffs, fields):
    """Add up the terms of an expression from the values of the sky and scan fields."""
    total = 0
    for (scan, sky, filt), c in expr.terms.items():
        if filt != 1 or (sky and sky.eth):
            raise ValueError("evaluate_pixel cannot evaluate derivatives or coefficients that depend on ell")
        factors = (*scan, sky) if sky else scan
        missing = {f.name for f in factors} - fields.keys()
        if missing:
            raise KeyError(f"no values for the fields {sorted(missing)}{kernel_hint(scan, missing)}")
        absent = {s.name for s in c.free_symbols} - coeffs.keys()
        if absent:
            raise KeyError(f"no values for the coefficients {sorted(absent)}")
        value = complex(c.subs({s: coeffs[s.name] for s in c.free_symbols}))
        total = total + value * scan_product(factors, fields)
    return total
