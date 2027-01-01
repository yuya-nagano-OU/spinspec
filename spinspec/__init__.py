"""spinspec: derive theoretical power spectra from a formula for the detector signal."""

from sympy import pi

from .algebra import Coeff, Expr, Mask, Orientation, Scan, Sky, SpinError, conj, eth, eth_bar, phase
from .bandpower import Bins
from .hwp import Mueller
from .map_making import Basis, KernelInputs, map_make
from .mask import mixing_matrix
from .orders import O
from .signal_model import Re, SignalModel, cis, cos, phi, psi, sin
from .spectrum import PowerSpectrum, SkyStats, SpectrumInputs, eb_spectra, power_spectrum

__all__ = [
    "Basis", "Bins", "Coeff", "Expr", "KernelInputs", "Mask", "Mueller", "O", "Orientation", "PowerSpectrum", "Re", "Scan", "SignalModel",
    "Sky", "SkyStats", "SpectrumInputs", "SpinError", "cis", "conj", "cos", "eb_spectra", "eth", "eth_bar", "map_make",
    "mixing_matrix", "phase", "phi", "pi", "power_spectrum", "psi", "sin",
]
