"""Frozen CWT (cmor2.0-1.0, PCHIP to grid, linear detrend, / sqrt(scale)) and Morlet boundary reliability.

Core reference implementation for GeneRhythm."""
import numpy as np
import pywt
from scipy.interpolate import PchipInterpolator
from scipy.special import erf


def raw_cwt(curves, times, grid, periods):
    curves = np.asarray(curves,float)
    interpolated = PchipInterpolator(times,curves,axis=-1)(grid)
    design = np.column_stack([np.ones(len(grid)),grid-np.mean(grid)])
    shape = interpolated.shape
    flat = interpolated.reshape(-1,len(grid))
    fit = np.linalg.lstsq(design,flat.T,rcond=None)[0]
    residual = (flat-(design@fit).T).reshape(shape)
    # Exact zero for constant/linear rows: numerical LS residual is not signal.
    residual[np.std(residual,axis=-1,ddof=1)<=1e-10] = 0
    dt = float(np.median(np.diff(grid)))
    scales = periods*pywt.central_frequency("cmor2.0-1.0")/dt
    coef,_ = pywt.cwt(residual,scales,"cmor2.0-1.0",sampling_period=dt,axis=-1)
    coef = np.moveaxis(coef,0,-2)/np.sqrt(scales[:,None])
    return coef


def fit_reference(coef):
    # donor x gene x period x time: a common, unperturbed gene reference
    # preserves between-donor amplitude while balancing gene magnitudes.
    reference = np.sqrt(np.mean(np.abs(coef)**2,axis=(0,2,3)))
    reference[reference<=1e-12] = 1.
    u = coef/reference[None,:,None,None]
    bound = np.quantile(np.abs(u),.99,axis=(0,1,3))
    bound = np.maximum(bound,1e-12)
    return reference,bound


def transform(coef,reference,bound):
    u = coef/np.asarray(reference)[None,:,None,None]
    return u/np.sqrt(np.asarray(bound)[None,None,:,None]**2+np.abs(u)**2)


def encode(values):
    return (.5+.5*np.stack([values.real,values.imag],axis=-3)).astype(np.float32)


def morlet_boundary_reliability(time, periods, wavelet, minimum_coverage=0.5):
    """Fraction of the squared Morlet envelope inside the observed time span.

    This is a deterministic kernel-coverage weight, not a statistical confidence
    probability or a claim that long-period oscillations have been resolved.
    """
    if not wavelet.startswith("cmor"):
        raise ValueError("CNN boundary weights currently require complex Morlet")
    import pywt
    bandwidth = float(wavelet[4:].split("-")[0])
    time, periods = np.asarray(time, float), np.asarray(periods, float)
    if time.ndim != 1 or len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("Time coordinates must be strictly increasing")
    if periods.ndim != 1 or np.any(periods <= 0):
        raise ValueError("Periods must be positive")
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in [0, 1]")
    physical_scale = periods * pywt.central_frequency(wavelet)
    width = physical_scale[:, None] * np.sqrt(bandwidth / 2.0)
    coverage = 0.5 * (erf((time[-1] - time[None, :]) / width)
                      - erf((time[0] - time[None, :]) / width))
    weights = np.where(coverage >= minimum_coverage, coverage, 0.0)
    if weights.sum() <= 0:
        raise ValueError("No wavelet cells satisfy the kernel-coverage threshold")
    return weights.astype(np.float32), coverage.astype(np.float32)
