"""Output: number_count_asymmetry (paper Fig 6 — asymmetry.pdf).

Per-colour-bin A(|z|) is computed by shifting each star by the iterated z_sun and binning
on a galactocentric grid symmetric about z=0 (paper's `calc_A`). Combine across colour bins
on the paper's variable-width |z| grid using the bootstrap-mean of medians (paper's
`bootstrap`). Plot mirrors paper layout:
  - small per-colour-bin scatter coloured by `plasma`,
  - black triangles with errorbars for the combined A_b per |z| bin,
  - twin error-bar pillars at the bottom showing the median per-bin error (black) and the
    spread of per-colour-bin A values per |z| bin (purple).
"""
from __future__ import annotations

import json
from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np

from cli_args import COLOUR_BIN_HIGH, COLOUR_BIN_LOW
from asymmetry import (
    PAPER_ZA_EDGES,
    load_profile_asymmetry,
)
from paper_style import apply_paper_style, colour_bin_palette


def main() -> int:
    args = parse_recipe_args(
        "N/S number-count asymmetry plot (paper Fig 6).",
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
        ),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles_path = out_dir / "number_count_profiles.h5"
    zsun_path = out_dir / "zsun_iterated.json"
    if not profiles_path.exists():
        raise SystemExit(f"Required upstream {profiles_path} not found.")
    if not zsun_path.exists():
        raise SystemExit(f"Required upstream {zsun_path} not found.")

    zsun_payload = json.loads(zsun_path.read_text())
    z_sun_pc = float(zsun_payload["value"])

    asym = load_profile_asymmetry(
        profiles_path,
        z_sun_pc=z_sun_pc,
        n_bootstrap=100000,
        bootstrap_protocol="paper_bug",
    )
    per_bin_profiles = asym.per_bin_profiles
    per_bin_brmin = asym.per_bin_brmin
    combined = asym.combined
    centres_zA = combined.abs_z

    # Paper bottom error pillars: per |z| bin, median per-star Poisson error (black) and
    # std of per-colour-bin A values (purple).
    n_zbins = len(centres_zA)
    median_err = np.full(n_zbins, np.nan)
    spread = np.full(n_zbins, np.nan)
    a_buckets: list[list[float]] = [[] for _ in range(n_zbins)]
    err_buckets: list[list[float]] = [[] for _ in range(n_zbins)]
    for prof in per_bin_profiles:
        if prof.abs_z.size == 0:
            continue
        idx = np.searchsorted(PAPER_ZA_EDGES, prof.abs_z, side="right") - 1
        for k, ai, ei in zip(idx, prof.asymmetry, prof.sigma_asym):
            if 0 <= k < n_zbins and np.isfinite(ai):
                a_buckets[k].append(float(ai))
                if np.isfinite(ei):
                    err_buckets[k].append(float(ei))
    for k in range(n_zbins):
        if len(a_buckets[k]) > 0:
            spread[k] = float(np.std(a_buckets[k]))
        if len(err_buckets[k]) > 0:
            median_err[k] = float(np.median(err_buckets[k]))

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(10, 7))

    # Per-colour-bin scatter (paper: small dots coloured by `plasma((b - 0.7) / span)`).
    for prof, br_min in zip(per_bin_profiles, per_bin_brmin):
        if prof.abs_z.size == 0:
            continue
        colour = colour_bin_palette(COLOUR_BIN_LOW, COLOUR_BIN_HIGH - 0.1, br_min)
        ax.plot(prof.abs_z, prof.asymmetry, ".", color=colour, ms=2)

    # Black triangles + error bars for the combined A_b.
    finite = np.isfinite(combined.asymmetry)
    ax.errorbar(
        centres_zA[finite],
        combined.asymmetry[finite],
        yerr=combined.sigma_asym[finite],
        color="k", fmt="^", ms=8, capsize=3.0, lw=2.0, zorder=100,
    )
    ax.axhline(0.0, color="k", ls="--", lw=1.0)

    # Bottom paired error pillars (paper: every fourth bin).
    i_step = 4
    pillar_y = -0.3
    sel = np.arange(0, n_zbins, i_step)
    ax.errorbar(
        centres_zA[sel] - 0.015,
        np.full(len(sel), pillar_y),
        yerr=median_err[sel],
        fmt=".", ms=0, capsize=2.0, color="k",
    )
    ax.errorbar(
        centres_zA[sel] + 0.015,
        np.full(len(sel), pillar_y),
        yerr=spread[sel],
        fmt=".", ms=0, capsize=2.0, color=plt.cm.plasma(0.3),
    )

    ax.set_xlabel(r"$z\,(\mathrm{kpc})$")
    ax.set_ylabel(r"$A$")
    ax.set_xlim(-0.1, 2.08)
    ax.set_ylim(-0.4, 0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "number_count_asymmetry.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Wrote {out_dir / 'number_count_asymmetry.png'}.  "
        f"Combined |z| points: {int(finite.sum())}.  z_sun = {z_sun_pc:.2f} pc."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
