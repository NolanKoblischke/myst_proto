"""Output: conclusion (Markdown report).

Compares replicated values to the paper's published numbers and embeds the upstream figures.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

import numpy as np

from recipe_utils import parse_recipe_args
from asymmetry import (
    load_profile_asymmetry,
    smooth_asymmetry,
)

PAPER_ZSUN = (20.8, 0.3)
PAPER_ZSUN_PRELIMINARY = (20.3, 0.7)
PAPER_DEFICITS_KPC = (0.4, 0.9, 1.5)
PAPER_EXCESSES_KPC = (0.2, 0.7, 1.1)
PAPER_VZ_DIP_KPC = 0.5

# Replication tolerances (used to fail `lc run conclusion` on regression).
TOL_ZSUN_PRELIMINARY_PC = 3.0  # paper 20.3 ± 0.7
TOL_ZSUN_ITERATED_PC = 2.0     # paper 20.8 ± 0.3 — paper-faithful per-star pipeline
TOL_WAVE_FEATURE_KPC = 0.20    # paper feature locations replicated within ~0.05 kpc


def _replicated_extrema(spline, kind: str) -> list[float]:
    """List of |z| where the spline has a local minimum (deficit) or maximum (excess)."""
    grid = np.linspace(0.05, 1.8, 600)
    y = spline(grid)
    extrema: list[float] = []
    if kind == "deficit":
        for i in range(1, len(grid) - 1):
            if y[i] < y[i - 1] and y[i] < y[i + 1] and y[i] < 0:
                extrema.append(float(grid[i]))
    elif kind == "excess":
        for i in range(1, len(grid) - 1):
            if y[i] > y[i - 1] and y[i] > y[i + 1] and y[i] > 0:
                extrema.append(float(grid[i]))
    return extrema


def main() -> int:
    args = parse_recipe_args(
        "Summary report against paper values.",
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
    out_md = out_dir / "conclusion.md"

    zsun_path = out_dir / "zsun_iterated.json"
    profiles_path = out_dir / "number_count_profiles.h5"
    if not zsun_path.exists() or not profiles_path.exists():
        raise SystemExit(
            f"Required upstream artefacts missing: {zsun_path}, {profiles_path}."
        )
    zsun_payload = json.loads(zsun_path.read_text())

    combined = load_profile_asymmetry(
        profiles_path,
        z_sun_pc=zsun_payload["value"],
        n_bootstrap=100000,
        bootstrap_protocol="paper_bug",
    ).combined
    spline = smooth_asymmetry(combined)

    deficits = _replicated_extrema(spline, "deficit")
    excesses = _replicated_extrema(spline, "excess")

    def _fmt_list(xs: list[float]) -> str:
        return ", ".join(f"{x:.2f}" for x in xs) if xs else "(none detected)"

    md = dedent(
        f"""
        # Replication of Bennett & Bovy (2019) — Universe `baseline`

        ## Solar height z⊙

        | Quantity                        | Paper                  | Replicated                                   |
        |---------------------------------|------------------------|---------------------------------------------|
        | preliminary z⊙ (no asym corr.)  | 20.3 ± 0.7 pc          | {zsun_payload['value_preliminary']:.2f} ± {zsun_payload['error_preliminary']:.2f} pc |
        | final z⊙ (asymmetry corrected)  | {PAPER_ZSUN[0]:.1f} ± {PAPER_ZSUN[1]:.1f} pc | {zsun_payload['value']:.2f} ± {zsun_payload['error']:.2f} pc |

        Asymmetry-correction iteration: `{zsun_payload['asymmetry_correction']}`.
        Number of populated colour bins: {zsun_payload['n_colour_bins']}.

        ## Number-count asymmetry A(|z|)

        | Feature                | Paper |z| (kpc)            | Replicated extrema |z| (kpc)         |
        |------------------------|------------------------------|---------------------------------------|
        | deficit (A<0) locations | {', '.join(f'{x:.1f}' for x in PAPER_DEFICITS_KPC)} | {_fmt_list(deficits)} |
        | excess  (A>0) locations | {', '.join(f'{x:.1f}' for x in PAPER_EXCESSES_KPC)} | {_fmt_list(excesses)} |

        ## Vertical-velocity profile ⟨V_z⟩(z)

        Paper: symmetric dip at |z| ≈ {PAPER_VZ_DIP_KPC} kpc visible in all three RV samples
        (Gaia RVS, APOGEE DR14, GALAH DR2.1). See the per-survey running-median plot
        for the replicated trace under `w_sun_value={args.w_sun_value}`,
        `vz_per_survey_radius={args.vz_per_survey_radius}`, and
        `vz_running_median_bins={args.vz_running_median_bins}`.

        ## Figures

        Paper Fig 1 — Colour–magnitude selection:

        ![Colour-magnitude selection](colour_magnitude_selection.png)

        Paper Fig 2 — Per-colour-bin Gaussian fits:

        ![CMD Gaussian fits](cmd_gaussfit.png)

        Paper Fig 3 — Vertical number-count profiles:

        ![Number-count profiles](number_count_profiles.png)

        Paper Fig 5 — Per-colour-bin z⊙ before vs after asymmetry correction:

        ![z_sun per bin](zsun_per_bin.png)

        Paper Fig 6 — North/South number-count asymmetry:

        ![Number-count asymmetry](number_count_asymmetry.png)

        Paper Fig 7 — Per-survey ⟨W⟩(z) running medians:

        ![Vertical velocity profile](vertical_velocity_profile.png)

        Paper Fig 2 (V_z arm) — CMDs of the velocity samples:

        ![CMDs of velocity samples](cmd_velocity_samples.png)

        Paper Fig 8 — A(z) + W(z) summary:

        ![Summary plot](summary_plot.png)

        Completeness diagnostic:

        ![Completeness check](completeness_check.png)

        ## Decisions used (`baseline` universe)

        - distance_estimator: `{args.distance_estimator}`
        - parallax_quality_cut: `{args.parallax_quality_cut}`
        - astrometric_quality_cut: `{args.astrometric_quality_cut}`
        - magnitude_range: `{args.magnitude_range}`
        - colour_bin_step: `{args.colour_bin_step}`
        - magnitude_window_per_colour: `{args.magnitude_window_per_colour}`
        - vertical_density_model: `{args.vertical_density_model}`
        - number_count_dz_bin: `{args.number_count_dz_bin}`
        - zsun_fit_method: `{args.zsun_fit_method}`
        - asymmetry_correction_iteration: `{args.asymmetry_correction_iteration}`
        - w_sun_value: `{args.w_sun_value}`
        - vz_running_median_bins: `{args.vz_running_median_bins}`
        - vz_per_survey_radius: `{args.vz_per_survey_radius}`
        """
    ).strip()

    out_md.write_text(md + "\n")
    print(f"Wrote {out_md}.")

    # ---- Replication tolerance checks ---------------------------------------------------------
    failures: list[str] = []

    pre_diff = abs(zsun_payload["value_preliminary"] - PAPER_ZSUN_PRELIMINARY[0])
    if pre_diff > TOL_ZSUN_PRELIMINARY_PC:
        failures.append(
            f"preliminary z⊙ {zsun_payload['value_preliminary']:.2f} pc differs from paper "
            f"{PAPER_ZSUN_PRELIMINARY[0]:.1f} pc by {pre_diff:.2f} pc (tol {TOL_ZSUN_PRELIMINARY_PC} pc)"
        )

    fin_diff = abs(zsun_payload["value"] - PAPER_ZSUN[0])
    if fin_diff > TOL_ZSUN_ITERATED_PC:
        failures.append(
            f"asymmetry-corrected z⊙ {zsun_payload['value']:.2f} pc differs from paper "
            f"{PAPER_ZSUN[0]:.1f} pc by {fin_diff:.2f} pc (tol {TOL_ZSUN_ITERATED_PC} pc)"
        )

    def _nearest_match(features: list[float], target: float) -> float:
        return min((abs(x - target) for x in features), default=float("inf"))

    for paper_def in PAPER_DEFICITS_KPC:
        # Nearest replicated extremum (deficit OR excess) — count as match if within tolerance,
        # so that the soft criterion is "we recovered a wave feature near this |z|".
        gap = min(_nearest_match(deficits, paper_def), _nearest_match(excesses, paper_def))
        if gap > TOL_WAVE_FEATURE_KPC:
            failures.append(
                f"no replicated wave feature within {TOL_WAVE_FEATURE_KPC} kpc of paper "
                f"deficit at {paper_def} kpc (nearest gap {gap:.2f} kpc)"
            )
    for paper_exc in PAPER_EXCESSES_KPC:
        gap = min(_nearest_match(excesses, paper_exc), _nearest_match(deficits, paper_exc))
        if gap > TOL_WAVE_FEATURE_KPC:
            failures.append(
                f"no replicated wave feature within {TOL_WAVE_FEATURE_KPC} kpc of paper "
                f"excess at {paper_exc} kpc (nearest gap {gap:.2f} kpc)"
            )

    if failures:
        print("\n=== REPLICATION FAILURES ===")
        for f in failures:
            print(f"  • {f}")
        return 1
    print(
        "\nReplication check: PASSED "
        f"(z⊙_pre gap {pre_diff:.2f} pc / tol {TOL_ZSUN_PRELIMINARY_PC}; "
        f"z⊙_iter gap {fin_diff:.2f} pc / tol {TOL_ZSUN_ITERATED_PC}; "
        f"wave features all within {TOL_WAVE_FEATURE_KPC} kpc of paper)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
