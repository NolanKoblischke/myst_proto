"""Output: completeness_check (paper Section 2 / CompletenessChecks notebook).

Diagnostic figure that re-runs the per-colour-bin n(z) under tightened parallax-quality and
Lindegren-2018 astrometric cuts to show the wave signal is robust. Mirrors the paper's
argument that omitting Lindegren cuts (paper choice) is justified because the qualitative
result does not change.

Decisions consumed:
  - ``parallax_quality_cut`` (universe value used as the "baseline" curve)
  - ``astrometric_quality_cut``
  - ``magnitude_range``
  - ``distance_estimator``
  - ``colour_bin_step``
  - ``magnitude_window_per_colour``
  - ``number_count_dz_bin``
"""
from __future__ import annotations

from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np

from cli_args import DZ_BIN_PC
from data_loader import load_gaia_number_counts
from selection import build_colour_bins, select_within_window


def _hist_z(df, bin_obj, dz_kpc: float, edges: np.ndarray) -> np.ndarray:
    sub = select_within_window(df, bin_obj)
    z_obs = sub["z_obs_kpc"].values
    counts, _ = np.histogram(z_obs, bins=edges)
    return counts


def main() -> int:
    args = parse_recipe_args(
        "Completeness diagnostic for the wave signal.",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "magnitude_range",
            "colour_bin_step",
            "magnitude_window_per_colour",
            "number_count_dz_bin",
        ),
    )

    if args.distance_estimator != "parallax_inversion":
        raise NotImplementedError(
            f"distance_estimator={args.distance_estimator!r} is not implemented for completeness."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "completeness_check.png"

    dz_pc = DZ_BIN_PC[args.number_count_dz_bin]
    dz_kpc = dz_pc / 1000.0
    edges = np.arange(-2.0, 2.0 + dz_kpc, dz_kpc)
    centres = 0.5 * (edges[:-1] + edges[1:])

    # Build the universe-baseline sample (whatever pe + astrometric cuts the universe uses)
    df_baseline = load_gaia_number_counts(
        parallax_quality_cut=args.parallax_quality_cut,
        magnitude_range=args.magnitude_range,
        astrometric_quality_cut=args.astrometric_quality_cut,
    )
    # Variants that exercise the parallax_quality + astrometric_quality knobs regardless of the
    # universe choice -- these are the comparisons the paper makes in CompletenessChecks.
    df_pe10 = load_gaia_number_counts(
        parallax_quality_cut="gt_10",
        magnitude_range=args.magnitude_range,
        astrometric_quality_cut=args.astrometric_quality_cut,
    )
    df_lindegren = load_gaia_number_counts(
        parallax_quality_cut=args.parallax_quality_cut,
        magnitude_range=args.magnitude_range,
        astrometric_quality_cut="lindegren_2018",
    )

    bins = build_colour_bins(
        df_baseline,
        colour_bin_step=args.colour_bin_step,
        magnitude_window_per_colour=args.magnitude_window_per_colour,
    )
    # Choose a representative bin near the middle of the colour range with the most stars.
    bins_sorted = sorted([b for b in bins if b.n_in_bin > 0], key=lambda b: -b.n_in_bin)
    if not bins_sorted:
        raise SystemExit("No populated colour bins -- check upstream sample selection.")
    rep = bins_sorted[0]

    counts_baseline = _hist_z(df_baseline, rep, dz_kpc, edges)
    counts_pe10 = _hist_z(df_pe10, rep, dz_kpc, edges)
    counts_lindegren = _hist_z(df_lindegren, rep, dz_kpc, edges)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    label_baseline = (
        f"baseline ({args.parallax_quality_cut}, "
        f"{'no Lindegren' if args.astrometric_quality_cut == 'none' else 'Lindegren'})"
    )

    for ax, counts_alt, alt_label, alt_color in (
        (ax1, counts_pe10, "parallax_over_error > 10", "C2"),
        (ax2, counts_lindegren, "Lindegren+2018 cuts applied", "C1"),
    ):
        ax.step(centres, counts_baseline, where="mid", color="C0", lw=1.0, label=label_baseline)
        ax.step(centres, counts_alt, where="mid", color=alt_color, lw=1.0, label=alt_label)
        ratio = np.where(counts_baseline > 0, counts_alt / np.maximum(counts_baseline, 1), np.nan)
        ax.plot(
            centres,
            ratio * counts_baseline.max(),
            color=alt_color,
            ls=":",
            lw=0.8,
            alpha=0.7,
            label="ratio (rescaled)",
        )
        ax.set_yscale("log")
        ax.set_xlabel("z_obs (kpc)")
        ax.legend(frameon=False, fontsize=8, loc="lower center")

    ax1.set_ylabel(f"counts / {dz_pc:.0f} pc")
    fig.suptitle(
        f"Completeness diagnostics — colour bin BP-RP {rep.br_min:.2f}-{rep.br_max:.2f} "
        f"(N={rep.n_in_bin})"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    print(
        f"Wrote {fig_path}.  "
        f"baseline n_total={int(counts_baseline.sum())}, "
        f"pe10 n_total={int(counts_pe10.sum())}, "
        f"lindegren n_total={int(counts_lindegren.sum())}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
