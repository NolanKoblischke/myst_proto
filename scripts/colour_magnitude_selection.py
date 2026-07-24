"""Output: colour_magnitude_selection (paper Fig 1 — cmd_hist.pdf).

Hexbin Gaia DR2 CMD with the per-bin selection boxes overlaid (paper's `vlines`/`hlines`
on top of `ax1.hexbin(bp_rp, mg, bins='log', cmap=inferno_white_zero, gridsize=100)`)
and a step histogram of `N_stars` per colour bin in a subplot below.

Sidecar parquet caches per-bin Gaussian centres, widths, and absolute-magnitude window edges
so downstream scripts (number-count profiles, asymmetry, completeness) re-use the same
selections without refitting.
"""
from __future__ import annotations

from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np

from asymmetry import calc_lim
from data_loader import load_gaia_cmd_sample, load_gaia_number_counts
from paper_style import apply_paper_style, inferno_white_zero
from selection import (
    build_colour_bins,
    colour_bin_edges,
    colour_bins_to_frame,
    select_within_window,
)


def main() -> int:
    args = parse_recipe_args(
        "Colour-magnitude selection diagram (paper Fig 1).",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "magnitude_range",
            "colour_bin_step",
            "magnitude_window_per_colour",
        ),
    )

    if args.distance_estimator != "parallax_inversion":
        raise NotImplementedError(
            "distance_estimator=bailer_jones_2018 is not implemented for this universe; "
            "only parallax_inversion is supported."
        )

    df = load_gaia_number_counts(
        parallax_quality_cut=args.parallax_quality_cut,
        magnitude_range=args.magnitude_range,
        astrometric_quality_cut=args.astrometric_quality_cut,
    )

    cmd_df = load_gaia_cmd_sample()

    bins = build_colour_bins(
        df,
        colour_bin_step=args.colour_bin_step,
        magnitude_window_per_colour=args.magnitude_window_per_colour,
        cmd_df=cmd_df,
    )
    edges = colour_bin_edges(args.colour_bin_step)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = out_dir / "colour_magnitude_selection.parquet"
    fig_path = out_dir / "colour_magnitude_selection.png"

    cb_frame = colour_bins_to_frame(bins)
    cb_frame.to_parquet(sidecar_path, index=False)

    # Paper Fig 1 layout: hexbin CMD on top (3:1 ratio), N_stars histogram below.
    apply_paper_style()
    cmap = inferno_white_zero()

    fig, (ax1, ax2) = plt.subplots(
        2, sharex=True, gridspec_kw={"height_ratios": [3, 1]}, figsize=(10, 12)
    )
    fig.subplots_adjust(hspace=0)

    # Top: hexbin CMD using the paper CMD-source sample.
    hb_x = cmd_df["bp_rp"].values
    hb_y = cmd_df["mg"].values
    finite = np.isfinite(hb_x) & np.isfinite(hb_y)
    ax1.hexbin(hb_x[finite], hb_y[finite], bins="log", cmap=cmap, gridsize=100)
    ax1.invert_yaxis()
    ax1.set_ylabel(r"$M_G$")
    # Paper Fig 1 framing — full Gaia stellar locus across the 250 pc sphere.
    ax1.set_xlim(-0.5, 5.0)
    ax1.set_ylim(15.5, -2.5)
    # Paper uses 2.5-mag y-tick spacing (-2.5, 0, 2.5, 5, …, 15).
    ax1.set_yticks(np.arange(-2.5, 15.5, 2.5))

    # Selection boxes: paper's `vlines`/`hlines` framing each bin window.
    # Use ``mgplot[i+1]`` style: vertical lines span the union of adjacent bins'
    # absolute-magnitude windows; horizontal lines close each box top and bottom.
    Mg_edges = np.array([[b.m_bright, b.m_faint] for b in bins])
    mgplot = np.zeros((len(edges) + 1, 2))
    mgplot[1:-1] = Mg_edges
    mgplot[0] = Mg_edges[0]
    mgplot[-1] = Mg_edges[-1]
    for i in range(len(edges)):
        ax1.vlines(edges[i], mgplot[i][0], mgplot[i + 1][1], color="k", lw=1.0)
        if i < len(edges) - 1:
            ax1.hlines(mgplot[i + 1][0], edges[i], edges[i + 1], color="k", lw=1.0)
            ax1.hlines(mgplot[i + 1][1], edges[i], edges[i + 1], color="k", lw=1.0)

    # Bottom: N_stars per colour bin AFTER the M_G window cut AND the per-bin
    # |z| < lim_high completeness cut. Paper's `sum(br_all[i].N)` is the histogrammed
    # count over `arange(-r, r)` with r = round(lim_high, 2) — i.e. only stars within
    # the cylinder's complete vertical range. This drops sharply at the red end where
    # lim_high → 0, matching paper Fig 1's bottom-panel shape.
    def _nstars_in_complete_volume(b) -> int:
        sub = select_within_window(df, b)
        _, lim_high = calc_lim(b.m_bright, b.m_faint)
        return int(np.sum(np.abs(sub["z_obs_kpc"].values) < lim_high))

    nstars = np.array([_nstars_in_complete_volume(b) for b in bins], dtype=float)
    nstars_step = np.append(nstars[0], nstars)  # paper: append leading value for matched length
    ax2.step(edges, nstars_step, "k", where="pre")
    ax2.set_xlabel(r"$G_{BP}-G_{RP}$")
    ax2.set_ylabel(r"$N_{stars}$")

    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Wrote {fig_path} and {sidecar_path}. "
        f"{len(bins)} colour bins, n_total={int(cb_frame['n_in_bin'].sum())}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
