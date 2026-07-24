"""Output: number_count_profiles (paper Fig 3 — ncounts.pdf).

For each BP-RP colour bin, build the heliocentric vertical-count histogram n(z_obs) at the
universe's `number_count_dz_bin`, fit the chosen `vertical_density_model`, and overlay the
best-fit profile. Plot mirrors paper layout: two panels (blue bins on left, red on right)
with stacked semilog profiles + residual subplots, plasma colormap. Sidecar HDF5 stores
per-bin histogram arrays, MCMC chains, and summary posterior statistics for downstream
re-use (zsun, asymmetry).
"""
from __future__ import annotations

from pathlib import Path

import h5py

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cli_args import (
    COLOUR_BIN_HIGH,
    COLOUR_BIN_LOW,
    DZ_BIN_PC,
    MCMC_PROTOCOLS,
    PAPER_BINW_KPC,
    PAPER_GUESS_PRELIM,
)
from asymmetry import calc_lim
from data_loader import load_gaia_number_counts
from density_model import get_model, optimize, run_mcmc
from paper_style import apply_paper_style, colour_bin_palette
from selection import (
    colour_bins_from_frame,
    select_within_window,
)


def _per_bin_grid(lim_high_kpc: float, dz_kpc: float) -> tuple[np.ndarray, np.ndarray]:
    """Paper's `misc.py:31`: linspace(-r, r, n) with r=round(lim_high, 2). Returns (edges, centres).

    The histogram is symmetric about z=0 by construction; no explicit upper-z cut is needed.
    """
    r = round(float(lim_high_kpc), 2)
    n_edges = max(int(round((2.0 * r) / dz_kpc)), 4)
    edges = np.linspace(-r, r, n_edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return edges, centres


def _read_panels_from_h5(sidecar_out: Path) -> list[dict]:
    panels: list[dict] = []
    with h5py.File(sidecar_out, "r") as f:
        bin_keys = sorted(k for k in f.keys() if k.startswith("bin_"))
        for k in bin_keys:
            grp = f[k]
            if "theta_med" not in grp:
                continue
            panels.append(
                {
                    "br_min": float(grp.attrs["br_min"]),
                    "br_max": float(grp.attrs["br_max"]),
                    "centres": grp["z_centres_kpc"][...],
                    "counts": grp["counts"][...],
                    "theta_med": grp["theta_med"][...],
                    "dz_kpc": float(grp.attrs["dz_kpc"]),
                }
            )
    return panels


def _draw_paper_two_panel(panels: list[dict], model, fig_path: Path) -> None:
    """Paper Fig 3 (ncounts.pdf) two-panel layout."""
    apply_paper_style()
    fig, axes = plt.subplots(
        2, 2,
        gridspec_kw={"height_ratios": [3, 1]},
        figsize=(14, 12),
        sharex="col",
    )
    fig.subplots_adjust(hspace=0, wspace=0.05)
    (ax_left_main, ax_right_main), (ax_left_res, ax_right_res) = axes
    if not panels:
        raise SystemExit("No populated colour bins — nothing to plot.")
    panels_desc = sorted(panels, key=lambda p: p["br_min"], reverse=True)
    half = len(panels_desc) // 2

    for i, p in enumerate(panels_desc):
        centres = p["centres"]
        counts = p["counts"].astype(float)
        theta = p["theta_med"]
        dz_kpc = p["dz_kpc"]
        z_axis = centres + theta[1] / 1000.0
        log_n = model.log_n([theta[0], theta[1] / 1000.0, *theta[2:]], centres)
        model_curve = np.exp(log_n) * dz_kpc
        m_max = float(np.max(model_curve)) if np.max(model_curve) > 0 else 1.0
        N_norm = counts / m_max
        M_norm = model_curve / m_max
        side_right = i < half
        ax_main = ax_right_main if side_right else ax_left_main
        ax_res = ax_right_res if side_right else ax_left_res
        offset_exp = i * (0.5 if side_right else 1.0)
        scale = 10.0 ** offset_exp
        colour = colour_bin_palette(COLOUR_BIN_LOW, COLOUR_BIN_HIGH - 0.1, p["br_min"])
        label = f"{p['br_min']:.1f}"
        ax_main.semilogy(z_axis, M_norm * scale, "k--", alpha=0.9, lw=1.2, zorder=30 - i)
        ax_main.semilogy(
            z_axis, N_norm * scale, ".",
            color=colour, label=label, ms=5, zorder=10 - i,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(M_norm > 0, (N_norm - M_norm) / M_norm, np.nan)
        ax_res.plot(z_axis, res, ".", color=colour, ms=4, zorder=20 - i)

    for ax_main in (ax_left_main, ax_right_main):
        ax_main.set_yticks([])
        handles, labels = ax_main.get_legend_handles_labels()
        if handles:
            ax_main.legend(
                handles[::-1], labels[::-1],
                markerscale=2, loc="lower left", frameon=False,
            )
    for ax_res in (ax_left_res, ax_right_res):
        ax_res.set_ylim(-0.25, 0.25)
        ax_res.axhline(0.0, color="0.6", lw=0.5)
        ax_res.set_xlabel(r"$z\,(\mathrm{kpc})$")
    ax_left_main.set_ylabel(r"$N$")
    ax_left_res.set_ylabel(r"$\delta$")
    ax_right_res.set_yticklabels([])
    ax_left_main.set_xlim(-2.6, 2.6)
    ax_right_main.set_xlim(-0.95, 0.95)

    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    def _configure(parser):
        parser.add_argument("--mcmc-walkers", type=int, default=100)
        parser.add_argument("--mcmc-burn", type=int, default=100)
        parser.add_argument("--mcmc-steps", type=int, default=1000)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument(
            "--mcmc-protocol",
            choices=MCMC_PROTOCOLS,
            default="paper_single_chain_discard_10pct",
            help="Paper's misc.py::calc_mcmc uses a single chain with the first 10%% discarded.",
        )
        parser.add_argument(
            "--require-paper-bins",
            action="store_true",
            help="Fail if fewer than 15 colour bins fit (paper requires 15 bins).",
        )
        parser.add_argument(
            "--replot-only",
            action="store_true",
            help="Skip the MCMC fit and re-plot from an existing number_count_profiles.h5.",
        )

    args = parse_recipe_args(
        "Per-colour-bin n(z) histograms + density fits.",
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
        ),
        configure=_configure,
    )

    if args.distance_estimator != "parallax_inversion":
        raise NotImplementedError(
            f"distance_estimator={args.distance_estimator!r} is not implemented"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_in = out_dir / "colour_magnitude_selection.parquet"
    sidecar_out = out_dir / "number_count_profiles.h5"
    fig_path = out_dir / "number_count_profiles.png"

    model = get_model(args.vertical_density_model)

    if args.replot_only:
        if not sidecar_out.exists():
            raise SystemExit(
                f"--replot-only set but {sidecar_out} not found — run the fit first."
            )
        panels = _read_panels_from_h5(sidecar_out)
        _draw_paper_two_panel(panels, model, fig_path)
        print(f"Wrote {fig_path} (replot-only). {len(panels)} bins.")
        return 0

    if not sidecar_in.exists():
        raise SystemExit(
            f"Required upstream sidecar {sidecar_in} not found — materialise "
            "colour_magnitude_selection first."
        )
    cb_frame = pd.read_parquet(sidecar_in)
    bins = colour_bins_from_frame(cb_frame)

    df = load_gaia_number_counts(
        parallax_quality_cut=args.parallax_quality_cut,
        magnitude_range=args.magnitude_range,
        astrometric_quality_cut=args.astrometric_quality_cut,
    )
    # Paper's per-bin DZ binwidth (NumberCount.ipynb cell 8). Decision-driven `number_count_dz_bin`
    # is honored only when the user picks a non-paper alternative; default uses the paper vector.
    use_paper_per_bin_dz = args.number_count_dz_bin == "dz_25pc"
    fallback_dz_pc = DZ_BIN_PC[args.number_count_dz_bin]

    # Collect per-bin (br_min, centres, counts, theta_med, dz_kpc) for the paper-style
    # two-panel plot built after the fit loop.
    panels: list[dict] = []

    paper_chain_protocol = args.mcmc_protocol == "paper_single_chain_discard_10pct"
    n_bins_fit = 0
    with h5py.File(sidecar_out, "w") as f:
        f.attrs["model"] = model.name
        f.attrs["zsun_fit_method"] = args.zsun_fit_method
        f.attrs["mcmc_protocol"] = args.mcmc_protocol
        f.attrs["per_bin_dz_kpc"] = (
            np.array(PAPER_BINW_KPC) if use_paper_per_bin_dz else np.full(len(bins), fallback_dz_pc / 1000.0)
        )

        for b in bins:
            if b.n_in_bin == 0:
                continue
            sub = select_within_window(df, b)
            if len(sub) < 50:
                continue
            z_obs = sub["z_obs_kpc"].values.astype(np.float64)
            # `calc_lim` uses the two-decimal `findbin` Mg edges (m_bright_fit /
            # m_faint_fit), matching `Mg_edges[i] = findbin(...)` in the original
            # notebook even when the ADQL query format-strings rounded to one
            # decimal (NumberCount.ipynb cell 7).
            lim_low_kpc, lim_high_kpc = calc_lim(b.m_bright_fit, b.m_faint_fit)

            # Per-bin histogram grid (paper misc.py:31, span ±round(lim_high, 2), per-bin DZ).
            if use_paper_per_bin_dz and b.index < len(PAPER_BINW_KPC):
                dz_kpc = PAPER_BINW_KPC[b.index]
            else:
                dz_kpc = fallback_dz_pc / 1000.0
            edges, centres = _per_bin_grid(lim_high_kpc, dz_kpc)
            counts, _ = np.histogram(z_obs, bins=edges)

            # Paper's misc.py:31-36 keeps two parallel histograms:
            #  - "raw" — the full (centres, counts) array on the symmetric grid
            #  - "nonzero" — `(centres != 0) & (counts != 0)` cut, used as `self.zbin/self.N`
            #    in the per-bin density fit and in the `calc_A` Asym_err
            # The fit then drops bins inside the bright-mag-cut completeness floor
            # (`abs(zbin) > lim_low`).
            nonzero_mask = (centres != 0.0) & (counts > 0)
            centres_nz = centres[nonzero_mask]
            counts_nz = counts[nonzero_mask]
            fit_mask_nz = np.abs(centres_nz) > lim_low_kpc
            centres_fit = centres_nz[fit_mask_nz]
            counts_fit = counts_nz[fit_mask_nz]

            # Per-bin MCMC initial guess from paper cell 8 (`guess_all`). Falls back to generic
            # for indices outside the table.
            if b.index < len(PAPER_GUESS_PRELIM):
                guess_paper = PAPER_GUESS_PRELIM[b.index]
                # Paper uses linear n0_guess; we want log10. Scale by max(counts_fit).
                n0_guess = guess_paper[0] * max(counts_fit.max(), 1.0)
                theta0 = np.array([
                    np.log10(max(n0_guess, 1.0)),
                    guess_paper[1] * 1000.0,  # zsun pc
                    guess_paper[2],            # H1 kpc
                    guess_paper[3],            # f
                    guess_paper[4],            # H2 kpc
                ])
            else:
                theta0 = None

            theta_opt = optimize(model, centres_fit, counts_fit, dz_kpc, theta0=theta0)

            if args.zsun_fit_method == "optimize_only":
                chain = None
                flat = theta_opt.reshape(1, -1)
                z_sun_samples = np.array([theta_opt[1]])
            else:
                chain, flat = run_mcmc(
                    model,
                    centres_fit,
                    counts_fit,
                    dz_kpc,
                    n_walkers=args.mcmc_walkers,
                    n_burn=args.mcmc_burn,
                    n_steps=args.mcmc_steps,
                    seed=args.seed + b.index,
                    theta0=theta0,
                    paper_chain_protocol=paper_chain_protocol,
                )
                z_sun_samples = flat[:, 1]
            theta_med = np.median(flat, axis=0)
            theta_lo = np.percentile(flat, 16, axis=0)
            theta_hi = np.percentile(flat, 84, axis=0)

            grp = f.create_group(f"bin_{b.index:02d}")
            grp.attrs["br_min"] = b.br_min
            grp.attrs["br_max"] = b.br_max
            grp.attrs["m_bright"] = b.m_bright
            grp.attrs["m_faint"] = b.m_faint
            grp.attrs["m_bright_fit"] = b.m_bright_fit
            grp.attrs["m_faint_fit"] = b.m_faint_fit
            grp.attrs["m_bright_query"] = b.m_bright_query
            grp.attrs["m_faint_query"] = b.m_faint_query
            grp.attrs["selection_rounding_mode"] = b.selection_rounding_mode
            grp.attrs["bprp_interval_policy"] = b.bprp_interval_policy
            grp.attrs["mu_M_G"] = b.mu
            grp.attrs["sigma_M_G"] = b.sigma
            grp.attrs["n_stars"] = int(len(sub))
            grp.attrs["lim_low_kpc"] = lim_low_kpc
            grp.attrs["lim_high_kpc"] = lim_high_kpc
            grp.attrs["dz_kpc"] = dz_kpc
            grp.attrs["n_hist_bins"] = int(centres.size)
            grp.attrs["n_nonzero_bins"] = int(centres_nz.size)
            grp.attrs["n_fit_bins"] = int(centres_fit.size)
            grp.attrs["n_zero_bins_in_fit"] = 0
            grp.create_dataset("z_centres_kpc", data=centres)
            grp.create_dataset("counts", data=counts)
            # Paper-faithful arrays: pre-fit nonzero histogram (`self.zbin` / `self.N`)
            # and the inner-completeness-cut fit histogram. Both are stored verbatim
            # for downstream re-use (asymmetry error bars use ``counts_nonzero``).
            grp.create_dataset("z_centres_raw_kpc", data=centres)
            grp.create_dataset("counts_raw", data=counts)
            grp.create_dataset("z_centres_nonzero_kpc", data=centres_nz)
            grp.create_dataset("counts_nonzero", data=counts_nz)
            grp.create_dataset("z_centres_fit_kpc", data=centres_fit)
            grp.create_dataset("counts_fit", data=counts_fit)
            grp.create_dataset(
                "z_helio_kpc", data=z_obs.astype(np.float32),
                compression="gzip", compression_opts=4,
            )
            grp.create_dataset("theta_opt", data=theta_opt)
            grp.create_dataset("theta_med", data=theta_med)
            grp.create_dataset("theta_lo", data=theta_lo)
            grp.create_dataset("theta_hi", data=theta_hi)
            grp.create_dataset("z_sun_samples", data=z_sun_samples)
            if chain is not None:
                grp.create_dataset("chain", data=chain)
            n_bins_fit += 1

            panels.append(
                {
                    "br_min": float(b.br_min),
                    "br_max": float(b.br_max),
                    "centres": centres,
                    "counts": counts,
                    "theta_med": theta_med,
                    "dz_kpc": dz_kpc,
                }
            )

    _draw_paper_two_panel(panels, model, fig_path)
    if args.require_paper_bins and n_bins_fit != 15:
        raise RuntimeError(
            f"Paper baseline requires 15 fitted colour bins; got {n_bins_fit}."
        )
    print(f"Wrote {fig_path} and {sidecar_out}. Bins fit: {len(panels)}/{len(bins)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
