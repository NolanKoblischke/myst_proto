"""Output: cmd_velocity_samples (paper Fig 2 of velocity arm — CMD_vel.pdf).

Three-panel hexbin CMDs for the Gaia RV / GALAH / APOGEE velocity samples, after the
per-survey cylinder cut.

If APOGEE×Gaia photometry is unavailable in the cached cross-match (older runs only saved
parallax + proper motion), the corresponding panel reports the gap rather than producing a
mis-leading hexbin. Re-run `data_loader.load_apogee_with_gaia_astrometry` with the updated
SELECT (now includes `phot_g_mean_mag, bp_rp`) to back-fill.
"""
from __future__ import annotations

from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt

from cli_args import VZ_PER_SURVEY_RADIUS_PC
from paper_style import apply_paper_style, inferno_white_zero
from velocity_samples import (
    apogee_cmd_xy,
    gaia_rvs_cmd_xy,
    galah_cmd_xy,
)


def main() -> int:
    args = parse_recipe_args(
        "CMDs of the three velocity samples (paper Fig 2 / CMD_vel).",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "vz_per_survey_radius",
        ),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "cmd_velocity_samples.png"

    radii = VZ_PER_SURVEY_RADIUS_PC[args.vz_per_survey_radius]
    pe_threshold = 5.0 if args.parallax_quality_cut == "gt_5" else 10.0

    bp_g, mg_g = gaia_rvs_cmd_xy(
        args.parallax_quality_cut, args.astrometric_quality_cut, radii["gaia_rvs"]
    )
    bp_h, mg_h = galah_cmd_xy(pe_threshold, radii["galah"])
    apg = apogee_cmd_xy(pe_threshold, radii["apogee"])

    apply_paper_style()
    cmap = inferno_white_zero()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(18, 6))
    fig.subplots_adjust(wspace=0.05)

    ax1.hexbin(bp_g, mg_g, bins="log", cmap=cmap, gridsize=120, mincnt=1)
    ax1.text(0.05, 0.05, r"$\mathrm{Gaia\,\,RV}$", transform=ax1.transAxes)
    ax2.hexbin(bp_h, mg_h, bins="log", cmap=cmap, gridsize=120, mincnt=1)
    ax2.text(0.05, 0.05, r"$\mathrm{GALAH}$", transform=ax2.transAxes)
    if apg is not None and len(apg[0]) > 0:
        ax3.hexbin(apg[0], apg[1], bins="log", cmap=cmap, gridsize=120, mincnt=1)
    else:
        ax3.text(
            0.5, 0.5,
            "APOGEE×Gaia photometry\nnot in cached cross-match\n(re-run loader to back-fill)",
            transform=ax3.transAxes, ha="center", va="center",
        )
    ax3.text(0.05, 0.05, r"$\mathrm{APOGEE}$", transform=ax3.transAxes)

    for ax in (ax1, ax2, ax3):
        ax.set_xlabel(r"$G_{BP}-G_{RP}$")
        ax.invert_yaxis()
        ax.set_xlim(-0.5, 5)
        ax.set_ylim(16, -5)
        # Paper Fig 2 of velocity arm uses 5-mag y-tick spacing (-5, 0, 5, 10, 15).
        ax.set_yticks([-5, 0, 5, 10, 15])
    ax1.set_ylabel(r"$M_G$")

    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Wrote {fig_path}.  Gaia RV: {len(bp_g)}, GALAH: {len(bp_h)}, "
        f"APOGEE: {'n/a' if apg is None else len(apg[0])}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
