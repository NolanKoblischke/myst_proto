"""Output: cmd_gaussfit (paper Fig 2 — CMD_gaussfit.pdf).

Three-panel histogram of M_G in selected colour bins (BP-RP 1.0–1.1, 1.5–1.6, 2.0–2.1)
with the paper's `findbin` Gaussian fit overlaid and the ±2σ window marked as dotted
vertical lines (M_bright, M_faint).

The paper code is `NumberCount.ipynb` cell `findbin` plus the fig 2 layout that
overplots `gaus(x, *popt)` on the 101-bin histogram and dotted lines at the rounded
±2σ cuts.
"""
from __future__ import annotations

from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from cli_args import COLOUR_BIN_LOW, COLOUR_BIN_STEP
from data_loader import load_gaia_cmd_sample
from paper_style import apply_paper_style
from selection import _gaussian, paper_findbin_window


# Paper Fig 2 chooses three representative colour bins.
PAPER_FIG2_BINS_BPRP: tuple[tuple[float, float], ...] = (
    (1.0, 1.1),
    (1.5, 1.6),
    (2.0, 2.1),
)


def _bin_index(br_min: float, step: float) -> int:
    return int(round((br_min - COLOUR_BIN_LOW) / step))


def main() -> int:
    args = parse_recipe_args(
        "CMD Gaussian fit per colour bin (paper Fig 2).",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "magnitude_range",
            "colour_bin_step",
            "magnitude_window_per_colour",
        ),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "cmd_gaussfit.png"

    try:
        cmd_df = load_gaia_cmd_sample()
    except RuntimeError as exc:
        raise SystemExit(
            f"cmd_gaussfit requires the CMD-source sample but it is unavailable: {exc!s}"
        )

    bp_rp = cmd_df["bp_rp"].values
    mg = cmd_df["mg"].values
    finite = np.isfinite(bp_rp) & np.isfinite(mg)
    bp_rp = bp_rp[finite]
    mg = mg[finite]

    step = COLOUR_BIN_STEP[args.colour_bin_step]

    apply_paper_style()
    # sharex so all three panels show the same M_G window — paper Fig 2 has a
    # single fixed x-range across the three colour-bin panels rather than
    # per-panel auto-scaling.
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(15, 5))

    for ax, (br_lo, br_hi) in zip(axes, PAPER_FIG2_BINS_BPRP):
        in_bin = (bp_rp > br_lo) & (bp_rp < br_hi)
        mag = mg[in_bin]
        if mag.size < 50:
            ax.text(0.5, 0.5, "n<50", transform=ax.transAxes, ha="center", va="center")
            continue
        y, edges_h = np.histogram(mag, bins=101)
        x = 0.5 * (edges_h[:-1] + edges_h[1:])
        idx = _bin_index(br_lo, step)
        around = paper_findbin_window(idx)
        peak = int(np.argmax(y))
        lo = max(peak - around[0], 0)
        hi = min(peak + around[1], len(x))
        a0 = float(y.max())
        mu0 = float(x[peak])
        try:
            popt, _ = curve_fit(
                _gaussian, x[lo:hi], y[lo:hi], p0=(a0, mu0, 1.0), maxfev=5000
            )
            a_fit, mu_fit, sigma_fit = popt
            sigma_fit = abs(float(sigma_fit))
            m_bright = round(float(mu_fit) - 2.0 * sigma_fit, 2)
            m_faint = round(float(mu_fit) + 2.0 * sigma_fit, 2)
        except Exception:
            mu_fit = float(np.median(mag))
            sigma_fit = float(np.std(mag))
            a_fit = float(y.max())
            m_bright = round(mu_fit - 2.0 * sigma_fit, 2)
            m_faint = round(mu_fit + 2.0 * sigma_fit, 2)

        ax.plot(x, y, "k.", ms=5)
        x_smooth = np.linspace(x[0], x[-1], 400)
        ax.plot(x_smooth, _gaussian(x_smooth, a_fit, mu_fit, sigma_fit), color="C0", lw=1.5)
        ax.axvline(m_bright, color="k", ls=":", lw=1.0)
        ax.axvline(m_faint, color="k", ls=":", lw=1.0)
        ax.set_xlabel(r"$M_G$")
        ax.text(
            0.05, 0.95,
            rf"${br_lo:.1f} < G_{{BP}}-G_{{RP}} < {br_hi:.1f}$",
            transform=ax.transAxes,
            ha="left", va="top",
        )

    axes[0].set_ylabel(r"$N_{stars}$")
    # Paper Fig 2 spans roughly M_G ∈ [2, 11] across all three panels.
    axes[0].set_xlim(2.0, 11.0)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {fig_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
