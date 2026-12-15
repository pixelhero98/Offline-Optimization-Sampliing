"""Equal-mass inverse-CDF grids and native scheduler coordinates."""

import numpy as np

from .networks import DENSITY_BINS, DENSITY_MIXTURE


def decode(mass, nfe):
    """Decode a positive 64-bin allocation into normalized progress from zero to one."""
    p = np.asarray(mass, dtype=np.float64)
    if (
        p.shape != (DENSITY_BINS,)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.isclose(p.sum(), 1, rtol=1e-6)
    ):
        raise ValueError("Expected 64 finite nonnegative masses summing to one")
    if type(nfe) is not int or nfe < 1:
        raise ValueError("NFE must be a positive integer")
    p = (1 - DENSITY_MIXTURE) * p + DENSITY_MIXTURE / len(p)
    cdf = np.r_[0.0, np.cumsum(p / p.sum())]
    cdf[-1] = 1.0
    grid = np.interp(np.linspace(0, 1, nfe + 1), cdf, np.linspace(0, 1, len(p) + 1))
    if np.any(np.diff(grid.astype("float32")) <= 0):
        raise ValueError("Grid collapses at sampler precision")
    return grid


def native_sigmas(nodes, sigma_max, sigma_min):
    """Map progress onto the finite flow interval used by Wan UniPC."""
    if np.allclose(nodes, np.linspace(0, 1, len(nodes)), rtol=0, atol=1e-14):
        return np.linspace(sigma_max, sigma_min, len(nodes))[:-1]
    return sigma_max + (sigma_min - sigma_max) * nodes[:-1]


def sd35_schedule(nodes):
    """Return the native shifted scheduler and the raw custom sigmas for Diffusers."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    nfe = len(nodes) - 1
    uniform = np.linspace(0, 1, nfe + 1)
    options = {}
    if not np.array_equal(nodes, uniform):
        raw = np.r_[np.linspace(scheduler.sigma_max, scheduler.sigma_min, nfe), 0.0]
        options["sigmas"] = np.interp(nodes, uniform, raw)[:-1].tolist()
    scheduler.set_timesteps(nfe, **options)
    if len(scheduler.timesteps) != nfe or not (scheduler.sigmas.diff() < 0).all():
        raise ValueError("Invalid SD3.5 native schedule")
    return scheduler, options
