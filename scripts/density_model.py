"""Vertical number-count density models, log-likelihood, and per-bin emcee MCMC.

Decisions consumed:
  - ``vertical_density_model``: double_sech2 (paper) | single_sech2 | double_exponential
  - ``zsun_fit_method``: mcmc_per_colour_then_bootstrap_mean | optimize_only | joint_fit_all_bins

The likelihood is Poisson on the binned counts: for an observed count c_i in a bin centred at
z_i with width ``dz`` (parsec), the model expectation is :math:`\\mu_i = N(z_i) \\cdot dz`
where :math:`N(z)` is the chosen density model evaluated at :math:`z_{obs}` (heliocentric).
``z_sun`` enters the model as the offset between the observed heliocentric bin centre and the
underlying Galactic-plane-symmetric profile.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class ModelSpec:
    name: str
    n_params: int
    param_names: tuple
    bounds: tuple   # tuple of (low, high)
    log_n: Callable  # function(theta, z_obs) -> log N(z_obs)
    initial: Callable  # function(z_obs, counts) -> theta0


def _log_double_sech2(theta, z_obs):
    """Paper's ``n_model`` (misc.py:118): n0*(sech²((z+zsun)/(2H1)) + f*sech²((z+zsun)/(2H2))).

    Parameterization matches paper exactly — log10(n0), linear (z_sun, H1, f, H2).
    z_sun is in kpc (caller converts from pc).
    """
    log10_n0, z_sun, h1, f, h2 = theta
    # Paper's bounds permit H1, H2 == 0 which produces div/0 → NaN → emcee deadlock.
    # Floor to a small positive scale so the model stays finite at the boundary.
    h1 = max(float(h1), 1e-6)
    h2 = max(float(h2), 1e-6)
    n0 = 10.0 ** log10_n0
    arg1 = (z_obs + z_sun) / (2.0 * h1)
    arg2 = (z_obs + z_sun) / (2.0 * h2)
    s1 = 1.0 / np.cosh(arg1)
    s2 = 1.0 / np.cosh(arg2)
    val = n0 * (s1 ** 2 + f * s2 ** 2)
    val = np.maximum(val, 1e-300)
    return np.log(val)


def _initial_double_sech2(z_obs, counts):
    """Generic initial guess. Per-bin overrides from cli_args.PAPER_GUESS_PRELIM are preferred."""
    nz = counts > 0
    if not nz.any():
        return np.array([0.0, 0.0, 0.3, 0.1, 0.6])
    log10_n0 = float(np.log10(max(counts.max(), 1.0)))
    return np.array([log10_n0, 0.0, 0.3, 0.1, 0.6])


def _log_single_sech2(theta, z_obs):
    log_n0, z_sun, log_h1 = theta
    n0 = np.exp(log_n0)
    h1 = np.exp(log_h1)
    arg1 = (z_obs + z_sun) / (2.0 * h1)
    val = n0 * (1.0 / np.cosh(arg1)) ** 2
    val = np.maximum(val, 1e-300)
    return np.log(val)


def _initial_single_sech2(z_obs, counts):
    nz = counts > 0
    if not nz.any():
        return np.array([0.0, 0.0, np.log(0.3)])
    return np.array([float(np.log(max(counts.max(), 1.0))), 0.0, np.log(0.3)])


def _log_double_exponential(theta, z_obs):
    log_n0, z_sun, log_f, log_h1, log_h2 = theta
    n0 = np.exp(log_n0)
    f = np.exp(log_f)
    h1 = np.exp(log_h1)
    h2 = np.exp(log_h2)
    val = n0 * np.exp(-np.abs(z_obs + z_sun) / h1) + f * np.exp(-np.abs(z_obs + z_sun) / h2)
    val = np.maximum(val, 1e-300)
    return np.log(val)


def _initial_double_exponential(z_obs, counts):
    nz = counts > 0
    if not nz.any():
        return np.array([0.0, 0.0, -2.0, np.log(0.3), np.log(0.6)])
    log_n0 = float(np.log(max(counts.max(), 1.0)))
    return np.array([log_n0, 0.0, log_n0 - 2.0, np.log(0.3), np.log(0.6)])


# Paper bounds (misc.py::nloglikelihood lines 107-114). z_sun in pc (we convert at evaluation),
# lengths in kpc (linear, not log). f is linear too.
# misc.py: params[2] H1 ∈ (0, 5); params[3] f ∈ (0, 10); params[4] H2 ∈ (0, 5).
_PAPER_LOG10_N0 = (-5.0, 20.0)
_PAPER_ZSUN_PC = (-100.0, 100.0)  # paper's `|zsun| < 0.1 kpc` → ±100 pc
_PAPER_H1 = (0.0, 5.0)
_PAPER_F = (0.0, 10.0)
_PAPER_H2 = (0.0, 5.0)

# Legacy bounds for the alternate (non-paper) models that still parameterize in log.
_LEGACY_LOG_F = (-15.0, 20.0)
_LEGACY_LOG_H = (np.log(0.05), np.log(5.0))


MODELS: Dict[str, ModelSpec] = {
    "double_sech2": ModelSpec(
        name="double_sech2",
        n_params=5,
        param_names=("log10_N0", "z_sun_pc", "H1_kpc", "f", "H2_kpc"),
        bounds=(_PAPER_LOG10_N0, _PAPER_ZSUN_PC, _PAPER_H1, _PAPER_F, _PAPER_H2),
        # bounds correspond to (log10_N0, z_sun_pc, H1_kpc, f, H2_kpc) in that order.
        log_n=_log_double_sech2,
        initial=_initial_double_sech2,
    ),
    "single_sech2": ModelSpec(
        name="single_sech2",
        n_params=3,
        param_names=("log_N0", "z_sun_pc", "log_H1_kpc"),
        bounds=(_PAPER_LOG10_N0, _PAPER_ZSUN_PC, _LEGACY_LOG_H),
        log_n=_log_single_sech2,
        initial=_initial_single_sech2,
    ),
    "double_exponential": ModelSpec(
        name="double_exponential",
        n_params=5,
        param_names=("log_N0", "z_sun_pc", "log_f", "log_H1_kpc", "log_H2_kpc"),
        bounds=(_PAPER_LOG10_N0, _PAPER_ZSUN_PC, _LEGACY_LOG_F, _LEGACY_LOG_H, _LEGACY_LOG_H),
        log_n=_log_double_exponential,
        initial=_initial_double_exponential,
    ),
}


def get_model(vertical_density_model: str) -> ModelSpec:
    return MODELS[vertical_density_model]


def _theta_to_kpc_zsun(theta_pc):
    """Internal: z_sun is parameterised in pc but distances are kpc → translate when evaluating."""
    out = list(theta_pc)
    out[1] = theta_pc[1] / 1000.0  # z_sun in kpc for use inside the kpc-scale model
    return out


def log_likelihood(theta, model: ModelSpec, z_centres_kpc, counts, dz_kpc):
    theta_eval = _theta_to_kpc_zsun(theta)
    log_rate = model.log_n(theta_eval, z_centres_kpc) + np.log(dz_kpc)
    rate = np.exp(log_rate)
    rate = np.minimum(rate, 1e30)
    # Poisson log-likelihood up to constant lgamma(c+1) (drop it; only relative ll matters).
    ll = float(np.sum(counts * log_rate - rate))
    if not np.isfinite(ll):
        return -np.inf
    return ll


def log_prior(theta, model: ModelSpec):
    for v, (lo, hi) in zip(theta, model.bounds):
        if not (lo <= v <= hi):
            return -np.inf
    return 0.0


def log_posterior(theta, model: ModelSpec, z_centres_kpc, counts, dz_kpc):
    lp = log_prior(theta, model)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, model, z_centres_kpc, counts, dz_kpc)


def optimize(model: ModelSpec, z_centres_kpc, counts, dz_kpc, theta0=None) -> np.ndarray:
    if theta0 is None:
        theta0 = model.initial(z_centres_kpc, counts)
    res = minimize(
        lambda t: -log_posterior(t, model, z_centres_kpc, counts, dz_kpc),
        theta0,
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-4},
    )
    return res.x if res.success or np.isfinite(res.fun) else theta0


def run_mcmc(
    model: ModelSpec,
    z_centres_kpc,
    counts,
    dz_kpc,
    n_walkers: int = 100,
    n_burn: int = 100,
    n_steps: int = 1000,
    seed: int = 0,
    theta0=None,
    paper_chain_protocol: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (chain[walkers, steps, params], flat_samples[n_steps*walkers, params]).

    When ``paper_chain_protocol`` is True, mimic ``misc.py::calc_mcmc`` exactly:
    one chain of ``n_steps`` steps, then discard the first ``round(n_steps*0.1)``
    samples (no separate burn-in run, no sampler reset). The default path keeps the
    burn-in/reset workflow used in earlier baselines.
    """
    import emcee  # local import: the module is heavy

    theta_opt = optimize(model, z_centres_kpc, counts, dz_kpc, theta0=theta0)
    rng = np.random.default_rng(seed)
    p0 = theta_opt + 1e-3 * rng.standard_normal(size=(n_walkers, model.n_params))
    # Re-clip to bounds in case the random kick pushed any walker out.
    for j, (lo, hi) in enumerate(model.bounds):
        p0[:, j] = np.clip(p0[:, j], lo + 1e-6, hi - 1e-6)
    sampler = emcee.EnsembleSampler(
        n_walkers,
        model.n_params,
        log_posterior,
        args=(model, z_centres_kpc, counts, dz_kpc),
    )
    if paper_chain_protocol:
        sampler.run_mcmc(p0, n_steps, progress=False)
        chain = sampler.get_chain()
        discard = int(round(n_steps * 0.1))
        flat = sampler.get_chain(discard=discard, flat=True)
        return chain, flat
    state = sampler.run_mcmc(p0, n_burn, progress=False)
    sampler.reset()
    sampler.run_mcmc(state, n_steps, progress=False)
    return sampler.get_chain(), sampler.get_chain(discard=0, flat=True)


# ----------------------------------------------------------------------------------------
# Asymmetry-aware likelihood (paper's `nasym_model` from NumberCount.ipynb cell ~74).
# ----------------------------------------------------------------------------------------


def log_likelihood_asym(theta, model: ModelSpec, z_centres_kpc, counts, dz_kpc, asym_func):
    """Asymmetry-aware Poisson log-likelihood.

    Multiplies the symmetric model rate by ``(1 + A(|z_gal|))`` north and
    ``(1 - A(|z_gal|))`` south, where ``z_gal = z_obs + z_sun``. Matches paper's
    ``nasym_model``: corrections enter the model, not the data.
    """
    theta_eval = _theta_to_kpc_zsun(theta)
    log_rate = model.log_n(theta_eval, z_centres_kpc) + np.log(dz_kpc)
    rate = np.exp(log_rate)
    z_gal = z_centres_kpc + theta[1] / 1000.0
    a = asym_func(np.abs(z_gal))
    factor = np.where(z_gal >= 0, 1.0 + a, 1.0 - a)
    factor = np.maximum(factor, 1e-3)
    rate = rate * factor
    rate = np.minimum(rate, 1e30)
    rate = np.maximum(rate, 1e-300)
    ll = float(np.sum(counts * np.log(rate) - rate))
    if not np.isfinite(ll):
        return -np.inf
    return ll


def log_posterior_asym(theta, model: ModelSpec, z_centres_kpc, counts, dz_kpc, asym_func):
    lp = log_prior(theta, model)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_asym(theta, model, z_centres_kpc, counts, dz_kpc, asym_func)


def optimize_asym(model: ModelSpec, z_centres_kpc, counts, dz_kpc, asym_func, theta0=None):
    if theta0 is None:
        theta0 = model.initial(z_centres_kpc, counts)
    res = minimize(
        lambda t: -log_posterior_asym(t, model, z_centres_kpc, counts, dz_kpc, asym_func),
        theta0,
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-4},
    )
    return res.x if res.success or np.isfinite(res.fun) else theta0


def run_mcmc_asym(
    model: ModelSpec,
    z_centres_kpc,
    counts,
    dz_kpc,
    asym_func,
    n_walkers: int = 100,
    n_burn: int = 100,
    n_steps: int = 1000,
    seed: int = 0,
    theta0=None,
    paper_chain_protocol: bool = False,
):
    """See ``run_mcmc`` for the paper-chain protocol semantics."""
    import emcee

    theta_opt = optimize_asym(model, z_centres_kpc, counts, dz_kpc, asym_func, theta0=theta0)
    rng = np.random.default_rng(seed)
    p0 = theta_opt + 1e-3 * rng.standard_normal(size=(n_walkers, model.n_params))
    for j, (lo, hi) in enumerate(model.bounds):
        p0[:, j] = np.clip(p0[:, j], lo + 1e-6, hi - 1e-6)
    sampler = emcee.EnsembleSampler(
        n_walkers,
        model.n_params,
        log_posterior_asym,
        args=(model, z_centres_kpc, counts, dz_kpc, asym_func),
    )
    if paper_chain_protocol:
        sampler.run_mcmc(p0, n_steps, progress=False)
        chain = sampler.get_chain()
        discard = int(round(n_steps * 0.1))
        flat = sampler.get_chain(discard=discard, flat=True)
        return chain, flat
    state = sampler.run_mcmc(p0, n_burn, progress=False)
    sampler.reset()
    sampler.run_mcmc(state, n_steps, progress=False)
    return sampler.get_chain(), sampler.get_chain(discard=0, flat=True)
