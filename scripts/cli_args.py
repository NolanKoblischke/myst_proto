"""Shared argparse helpers — every recipe registers the same decision flags via these helpers."""
from __future__ import annotations

import argparse


_DECISION_CHOICES = {
    "distance_estimator": ("parallax_inversion", "bailer_jones_2018"),
    "parallax_quality_cut": ("gt_5", "gt_10"),
    "astrometric_quality_cut": ("none", "lindegren_2018"),
    "magnitude_range": ("g_7_to_17", "g_8_to_17", "g_7_to_16"),
    "colour_bin_step": ("step_0p1", "step_0p05", "step_0p2"),
    "magnitude_window_per_colour": ("gaussian_2sigma", "gaussian_1p5sigma", "gaussian_3sigma"),
    "vertical_density_model": ("double_sech2", "single_sech2", "double_exponential"),
    "number_count_dz_bin": ("dz_25pc", "dz_50pc", "dz_10pc"),
    "zsun_fit_method": (
        "mcmc_per_colour_then_bootstrap_mean",
        "optimize_only",
        "joint_fit_all_bins",
    ),
    "asymmetry_correction_iteration": ("iterate", "single_pass"),
    "w_sun_value": ("schoenrich_7p25", "bland_hawthorn_7p1", "coskunoglu_7p44"),
    "vz_running_median_bins": ("variable_25_100pc", "fixed_50pc", "count_based_running_median"),
    "vz_per_survey_radius": ("paper_radii", "uniform_500pc", "uniform_2kpc"),
}


def add_decisions(parser: argparse.ArgumentParser, *names: str) -> None:
    """Register the named decisions as required CLI flags on ``parser``.

    `lc run` passes every universe decision (plus ``--universe``) to every recipe
    regardless of which decisions a given recipe actually consumes, so each script
    must accept all decision flags. The flags this script lists in ``names`` are
    marked ``required``; the rest are registered as optional and ignored at parse
    time. ``--universe`` is also accepted (and ignored).
    """
    used = set(names)
    for name in used:
        if name not in _DECISION_CHOICES:
            raise KeyError(f"Unknown decision id '{name}'")
    # Register each decision once. Required if used by this script, optional otherwise.
    for name, choices in _DECISION_CHOICES.items():
        parser.add_argument(
            f"--{name}",
            required=name in used,
            choices=choices,
            help=f"Decision: {name}" + ("" if name in used else " (unused by this script)"),
        )
    # `lc run` always passes --universe. We use it to construct the output directory
    # via convention (results/<universe>/...) since lightcone-cli does not set an env var.
    parser.add_argument("--universe", required=False, default="baseline", help="Universe id (passed by lc run).")


def default_out_dir(args) -> str:
    """Conventional output directory for a recipe: results/<universe>.

    Honours an explicit --out-dir if the script defines one. Otherwise honours the LC_OUTPUT_DIR
    env var. Otherwise derives from --universe.
    """
    import os
    explicit = getattr(args, "out_dir", None)
    if explicit:
        return explicit
    env = os.environ.get("LC_OUTPUT_DIR")
    if env:
        return env
    return f"results/{args.universe}"


# Concrete numerical mappings for option ids ----------------------------------------------------

PARALLAX_OVER_ERROR = {"gt_5": 5.0, "gt_10": 10.0}
G_RANGE = {"g_7_to_17": (7.0, 17.0), "g_8_to_17": (8.0, 17.0), "g_7_to_16": (7.0, 16.0)}
COLOUR_BIN_STEP = {"step_0p1": 0.1, "step_0p05": 0.05, "step_0p2": 0.2}
MAGNITUDE_WINDOW_SIGMA = {"gaussian_2sigma": 2.0, "gaussian_1p5sigma": 1.5, "gaussian_3sigma": 3.0}
DZ_BIN_PC = {"dz_25pc": 25.0, "dz_50pc": 50.0, "dz_10pc": 10.0}
W_SUN_KMS = {"schoenrich_7p25": 7.25, "bland_hawthorn_7p1": 7.1, "coskunoglu_7p44": 7.44}
VZ_PER_SURVEY_RADIUS_PC = {
    # (gaia_rvs, apogee, galah) cylinder radii in parsec
    "paper_radii": {"gaia_rvs": 250.0, "apogee": 500.0, "galah": 2000.0},
    "uniform_500pc": {"gaia_rvs": 500.0, "apogee": 500.0, "galah": 500.0},
    "uniform_2kpc": {"gaia_rvs": 2000.0, "apogee": 2000.0, "galah": 2000.0},
}

# Paper colour-bin range (BP-RP). Paper Fig 3 visibly shows 15 br_min
# labels (0.7, 0.8, …, 2.1), so the last analysis bin is [2.1, 2.2).
# Edges built as np.arange(0.7, 2.2 + 1e-9, 0.1) → 16 edges → 15 bins.
COLOUR_BIN_LOW = 0.7
COLOUR_BIN_HIGH = 2.2

# Paper's per-bin density-fit binwidth `binw_all` (NumberCount.ipynb cell 8) — narrower
# bins for fainter (redder) colour bins where lim_high is small.
PAPER_BINW_KPC = [
    0.025, 0.025, 0.025, 0.025, 0.025, 0.025,
    0.020, 0.020, 0.020,
    0.015, 0.015, 0.015,
    0.010, 0.010, 0.010,
]

# Paper's per-bin preliminary-fit MCMC initial guess `guess_all`
# (NumberCount.ipynb cell 8): [n0_guess, zsun_kpc, H1, f, H2].
# Note paper's n0 is in (stars / kpc / area) so units depend on bin; we re-scale at use time.
PAPER_GUESS_PRELIM = [
    [0.8, 0.03, 0.10, 0.10, 0.5],
    [0.8, 0.03, 0.10, 0.10, 0.5],
    [0.8, 0.03, 0.20, 0.10, 0.5],
    [0.8, 0.03, 0.20, 0.10, 0.4],
    [0.8, 0.03, 0.20, 0.15, 0.4],
    [0.8, 0.03, 0.20, 0.15, 0.4],
    [0.7, 0.03, 0.20, 0.15, 0.4],
    [0.7, 0.03, 0.20, 0.15, 0.4],
    [0.6, 0.03, 0.20, 0.15, 0.4],
    [0.7, 0.03, 0.20, 0.15, 0.3],
    [0.7, 0.03, 0.20, 0.25, 0.4],
    [0.7, 0.03, 0.20, 0.25, 0.4],
    [0.7, 0.03, 0.20, 0.25, 0.4],
    [0.7, 0.03, 0.20, 0.25, 0.4],
    [0.8, 0.03, 0.10, 0.10, 0.4],
]

# Paper's per-bin asymmetry-aware-fit MCMC initial guess `zsun_guess`
# (NumberCount.ipynb cell 20): [log10(n0), zsun_kpc, H1, f, H2].
PAPER_GUESS_ASYM = [
    [3.5, 0.03, 0.10, 0.10, 0.5],
    [3.5, 0.03, 0.10, 0.10, 0.5],
    [3.5, 0.03, 0.20, 0.10, 0.5],
    [3.5, 0.03, 0.20, 0.10, 0.4],
    [3.5, 0.03, 0.20, 0.15, 0.4],
    [3.5, 0.03, 0.20, 0.15, 0.4],
    [3.5, 0.03, 0.20, 0.15, 0.4],
    [3.5, 0.03, 0.20, 0.15, 0.4],
    [3.0, 0.03, 0.20, 0.15, 0.4],
    [3.5, 0.03, 0.20, 0.15, 0.3],
    [3.5, 0.03, 0.20, 0.25, 0.4],
    [3.5, 0.03, 0.20, 0.25, 0.4],
    [3.0, 0.03, 0.20, 0.25, 0.4],
    [3.5, 0.03, 0.20, 0.25, 0.4],
    [3.5, 0.03, 0.10, 0.10, 0.4],
]

# Paper number-count cylinder radius (kpc) and 250 pc cap regardless of universe — paper uses the
# 250 pc disc cylinder for *all* number-count work; only the V_z arm varies the cylinder size.
NUMBER_COUNT_CYLINDER_KPC = 0.25


# Paper-exact bootstrap protocol for `bootstrap()` in misc.py:
#  - "default":      idx ~ randint(0, n) — standard with-replacement bootstrap.
#  - "paper_bug":    idx ~ randint(0, n-1) — the original code's off-by-one that
#    accidentally excludes the last colour bin every time.
BOOTSTRAP_PROTOCOLS = ("default", "paper_bug")
BOOTSTRAP_DEFAULT_N = 10000

# Paper MCMC chain protocol for ``run_mcmc`` / ``run_mcmc_asym``:
#  - "burn_then_keep": run burn-in, reset, run main; keep all main samples.
#  - "paper_single_chain_discard_10pct": single chain of n_steps; discard the
#    first round(n_steps*0.1) samples (matches misc.py::calc_mcmc).
MCMC_PROTOCOLS = ("burn_then_keep", "paper_single_chain_discard_10pct")
