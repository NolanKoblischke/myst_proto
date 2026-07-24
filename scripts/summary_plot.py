"""Output: summary_plot (paper Fig 8 — summary_plot.pdf).

Two-panel summary: A(z) on top (mirrored across z=0 to show the antisymmetric structure
that the asymmetry definition encodes), and ⟨W⟩(z) for the Gaia RV sample below.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np

from cli_args import VZ_PER_SURVEY_RADIUS_PC
from paper_style import apply_paper_style
from velocity_samples import gaia_rvs_chunked_table
from vz_transform import running_median_vz, vz_galactic


def _gaia_rv_running(parallax_quality_cut, astrometric_quality_cut, w_sun_value, vz_running_median_bins, radius_pc):
    sub = gaia_rvs_chunked_table(parallax_quality_cut, astrometric_quality_cut, radius_pc)
    vz = vz_galactic(
        sub["ra"].values,
        sub["dec"].values,
        sub["pmra"].values,
        sub["pmdec"].values,
        sub["radial_velocity"].values,
        sub["distance_kpc"].values,
        w_sun_value=w_sun_value,
    )
    return running_median_vz(sub["z_obs_kpc"].values, vz, vz_running_median_bins=vz_running_median_bins)


def main() -> int:
    args = parse_recipe_args(
        "Summary plot (paper Fig 8 — summary_plot.pdf).",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "magnitude_range",
            "colour_bin_step",
            "magnitude_window_per_colour",
            "vertical_density_model",
            "number_count_dz_bin",
            "zsun_fit_method",
            "asymmetry_correction_iteration",
            "w_sun_value",
            "vz_running_median_bins",
            "vz_per_survey_radius",
        ),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "summary_plot.png"

    asym_path = out_dir / "zsun_corrected_counts.h5"
    zsun_path = out_dir / "zsun_iterated.json"
    if not asym_path.exists() or not zsun_path.exists():
        raise SystemExit("Required upstream zsun_corrected_counts.h5 / zsun_iterated.json missing.")

    with h5py.File(asym_path, "r") as f:
        za = f["za_centres_kpc"][...]
        a_b = f["za_mean"][...]
        a_err = f["za_err"][...]
    z_sun_pc = float(json.loads(zsun_path.read_text())["value"])

    radii = VZ_PER_SURVEY_RADIUS_PC[args.vz_per_survey_radius]
    rm = _gaia_rv_running(
        args.parallax_quality_cut, args.astrometric_quality_cut,
        args.w_sun_value, args.vz_running_median_bins, radii["gaia_rvs"],
    )

    # Apply z_sun shift to put W on a galactocentric axis (paper does +0.0209 kpc).
    z_shift = z_sun_pc / 1000.0
    valid_w = (rm.n_per_bin > 0) & np.isfinite(rm.vz_median)
    z_w = rm.z_kpc[valid_w] + z_shift
    w_med = rm.vz_median[valid_w]
    w_err = 0.5 * (rm.vz_hi[valid_w] - rm.vz_lo[valid_w])

    # Trim asymmetry to |z| < 1 kpc (paper crop).
    mask = (za >= 0) & (za < 1.0) & np.isfinite(a_b)
    z_a = za[mask]
    a_pos = a_b[mask]
    a_err_pos = a_err[mask]

    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(2, sharex=True, figsize=(8, 9))
    fig.subplots_adjust(hspace=0.05)

    # Top: A vs z, mirrored — paper plots A at +z and -A at -z to show the antisymmetric
    # nature of the wave signature.
    ax1.plot(z_a, a_pos, "k.-")
    ax1.plot(-z_a, -a_pos, "k.-")
    ax1.errorbar(z_a, a_pos, yerr=a_err_pos, marker="None", ls="None", color="C0")
    ax1.errorbar(-z_a, -a_pos, yerr=a_err_pos, marker="None", ls="None", color="C0")
    ax1.axhline(0.0, ls=":", color="C0")
    ax1.set_ylabel(r"$A$")
    # Paper Fig 8 top panel ranges to ±0.12 with 0.05-step y-ticks so the
    # peaks/troughs at z ≈ ±0.45 kpc do not touch the frame.
    ax1.set_ylim(-0.12, 0.12)
    ax1.set_yticks([-0.1, -0.05, 0.0, 0.05, 0.1])

    # Bottom: <W> vs z.
    ax2.plot(z_w, w_med, "k.-")
    ax2.errorbar(z_w, w_med, yerr=w_err, marker="None", ls="None", color="C0")
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(-4.0, 4.0)
    # Paper Fig 8 bottom panel uses 2-step y-ticks.
    ax2.set_yticks([-4, -2, 0, 2, 4])
    ax2.set_xlabel(r"$z\,(\mathrm{kpc})$")
    ax2.set_ylabel(r"$W\,(\mathrm{km\,s}^{-1})$")

    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}. {len(z_a)} A bins; {int(valid_w.sum())} W bins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
