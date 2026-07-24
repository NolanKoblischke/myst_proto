"""Output: zsun (paper Section 3 — z_sun = 20.8 ± 0.3 pc after asymmetry correction).

Reads per-bin chains, per-bin grids, and per-star z_helio arrays from
`number_count_profiles.h5`, computes the bootstrap-mean of per-bin z_sun across colour
bins (preliminary), then -- if `asymmetry_correction_iteration` is `iterate` -- builds
the per-star asymmetry profile per colour bin (paper's `calc_A`), combines across bins
on the paper's variable-width |z| grid, fits an interpolating CubicSpline through the
combined values, and re-fits each colour bin with the asymmetry-aware likelihood
(paper's `nasym_model`) using paper's per-bin starting points (`zsun_guess`, cell 20).
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cli_args import (
    BOOTSTRAP_DEFAULT_N,
    BOOTSTRAP_PROTOCOLS,
    MCMC_PROTOCOLS,
    PAPER_GUESS_ASYM,
)
from asymmetry import (
    combine_asymmetry,
    per_bin_asymmetry,
    smooth_asymmetry,
)
from density_model import get_model, run_mcmc_asym
from paper_style import apply_paper_style


def _bootstrap_median(
    values: np.ndarray,
    n_boot: int = BOOTSTRAP_DEFAULT_N,
    seed: int = 0,
    protocol: str = "default",
) -> tuple[float, float]:
    """Paper's ``bootstrap`` from misc.py:230 — mean of bootstrapped medians + std of medians.

    The paper's helper used ``random.randint(0, len(x)-1)`` which (because numpy's
    randint is exclusive on the high side) silently excluded the last colour-bin
    index from every resample. ``protocol="paper_bug"`` reproduces that off-by-one.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    high = n - 1 if protocol == "paper_bug" else n
    if high <= 0:
        return float(np.nanmedian(values)), 0.0
    idx = rng.integers(0, high, size=(n_boot, n))
    medians = np.nanmedian(values[idx], axis=1)
    return float(np.mean(medians)), float(np.std(medians))


def _theta0_from_paper_asym(idx: int, counts_fit: np.ndarray) -> np.ndarray | None:
    if idx >= len(PAPER_GUESS_ASYM):
        return None
    g = PAPER_GUESS_ASYM[idx]
    return np.array([
        float(g[0]),               # log10(n0) — paper hardcodes 3.5 / 3.0
        float(g[1]) * 1000.0,      # zsun pc
        float(g[2]),               # H1 kpc
        float(g[3]),               # f
        float(g[4]),               # H2 kpc
    ])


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
            "--bootstrap-protocol",
            choices=BOOTSTRAP_PROTOCOLS,
            default="paper_bug",
            help="Default reproduces the off-by-one in misc.py::bootstrap.",
        )
        parser.add_argument(
            "--bootstrap-n-preliminary",
            type=int,
            default=100000,
            help="Paper NumberCount.ipynb uses n_resamp=100000 for the preliminary aggregate.",
        )
        parser.add_argument(
            "--bootstrap-n-final",
            type=int,
            default=10000,
            help="Paper NumberCount.ipynb uses n_resamp=10000 for the asymmetry-aware final.",
        )

    args = parse_recipe_args(
        "Bootstrap-mean z_sun + asymmetry-aware refit.",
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
        configure=_configure,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_path = out_dir / "number_count_profiles.h5"
    if not in_path.exists():
        raise SystemExit(f"Required upstream {in_path} not found.")

    model = get_model(args.vertical_density_model)

    per_bin_idx: list[int] = []
    per_bin_zhelio: list[np.ndarray] = []
    per_bin_lim_low: list[float] = []
    per_bin_lim_high: list[float] = []
    per_bin_centres: list[np.ndarray] = []   # raw symmetric grid centres (paper `mid`).
    per_bin_counts: list[np.ndarray] = []    # raw counts on that grid.
    per_bin_centres_fit: list[np.ndarray] = []   # paper `b.zbin` (nonzero + lim_low cut).
    per_bin_counts_fit: list[np.ndarray] = []    # paper `b.N` on that grid.
    per_bin_dz: list[float] = []
    per_bin_zsun_pre: list[float] = []
    per_bin_zsun_pre_lo: list[float] = []
    per_bin_zsun_pre_hi: list[float] = []
    per_bin_brmin: list[float] = []

    with h5py.File(in_path, "r") as f:
        bin_keys = sorted(k for k in f.keys() if k.startswith("bin_"))
        for k in bin_keys:
            grp = f[k]
            if "z_sun_samples" not in grp or "z_helio_kpc" not in grp:
                continue
            samples = grp["z_sun_samples"][...]
            med = float(np.median(samples))
            lo = float(np.percentile(samples, 16))
            hi = float(np.percentile(samples, 84))
            per_bin_zsun_pre.append(med)
            per_bin_zsun_pre_lo.append(med - lo)
            per_bin_zsun_pre_hi.append(hi - med)
            per_bin_counts.append(grp["counts"][...])
            per_bin_centres.append(grp["z_centres_kpc"][...])
            # Paper-faithful arrays: same `b.N`/`b.zbin` the per-bin density fit used.
            # Falls back to recomputing the mask if the upstream sidecar predates
            # the literal-histogram split.
            if "counts_fit" in grp:
                per_bin_counts_fit.append(grp["counts_fit"][...])
                per_bin_centres_fit.append(grp["z_centres_fit_kpc"][...])
            else:
                cnt = grp["counts"][...]
                ctr = grp["z_centres_kpc"][...]
                lim_low_kpc = float(grp.attrs["lim_low_kpc"])
                m = (ctr != 0.0) & (cnt > 0) & (np.abs(ctr) > lim_low_kpc)
                per_bin_counts_fit.append(cnt[m])
                per_bin_centres_fit.append(ctr[m])
            per_bin_zhelio.append(grp["z_helio_kpc"][...].astype(np.float64))
            per_bin_lim_low.append(float(grp.attrs["lim_low_kpc"]))
            per_bin_lim_high.append(float(grp.attrs["lim_high_kpc"]))
            per_bin_dz.append(float(grp.attrs["dz_kpc"]))
            per_bin_idx.append(int(k.removeprefix("bin_")))
            per_bin_brmin.append(float(grp.attrs["br_min"]))

    per_bin_zsun_pre = np.array(per_bin_zsun_pre)
    per_bin_zsun_pre_lo = np.array(per_bin_zsun_pre_lo)
    per_bin_zsun_pre_hi = np.array(per_bin_zsun_pre_hi)
    per_bin_brmin = np.array(per_bin_brmin)
    paper_chain_protocol = args.mcmc_protocol == "paper_single_chain_discard_10pct"
    pre_mean, pre_err = _bootstrap_median(
        per_bin_zsun_pre,
        n_boot=args.bootstrap_n_preliminary,
        seed=args.seed,
        protocol=args.bootstrap_protocol,
    )

    per_bin_zsun_final_lo = np.zeros_like(per_bin_zsun_pre)
    per_bin_zsun_final_hi = np.zeros_like(per_bin_zsun_pre)
    if args.asymmetry_correction_iteration == "single_pass":
        final_mean = pre_mean
        final_err = pre_err
        per_bin_zsun_final = per_bin_zsun_pre
        per_bin_zsun_final_lo = per_bin_zsun_pre_lo
        per_bin_zsun_final_hi = per_bin_zsun_pre_hi
        spline = None
        combined_profile = None
    else:
        # 1. Build per-star, per-colour-bin A(|z|) using preliminary z_sun.
        per_bin_profiles = [
            per_bin_asymmetry(
                z_helio_kpc=zh,
                lim_low_kpc=lo,
                lim_high_kpc=hi,
                z_sun_pc=pre_mean,
                binw_kpc=dz,
            )
            for zh, lo, hi, dz in zip(
                per_bin_zhelio, per_bin_lim_low, per_bin_lim_high, per_bin_dz
            )
        ]
        # 2. Combine across colour bins on the paper's variable-width |z| grid.
        combined_profile = combine_asymmetry(
            per_bin_profiles,
            n_bootstrap=args.bootstrap_n_preliminary,
            seed=args.seed,
            bootstrap_protocol=args.bootstrap_protocol,
        )
        # 3. Interpolating CubicSpline through the combined values.
        spline = smooth_asymmetry(combined_profile)

        # 4. Single asymmetry-aware MCMC fit per colour bin, on the paper's
        # `b.zbin / b.N` arrays (nonzero + lim_low cut). Use the stored sidecar
        # objects so this is identical to what the per-bin density fit consumed.
        per_bin_zsun_final = []
        per_bin_zsun_final_lo_l: list[float] = []
        per_bin_zsun_final_hi_l: list[float] = []
        for j in range(len(per_bin_counts_fit)):
            dz_kpc = per_bin_dz[j]
            z_fit = per_bin_centres_fit[j]
            cnt_fit = per_bin_counts_fit[j]
            if cnt_fit.sum() < 50:
                per_bin_zsun_final.append(per_bin_zsun_pre[j])
                per_bin_zsun_final_lo_l.append(per_bin_zsun_pre_lo[j])
                per_bin_zsun_final_hi_l.append(per_bin_zsun_pre_hi[j])
                continue
            theta0 = _theta0_from_paper_asym(per_bin_idx[j], cnt_fit)
            if args.zsun_fit_method == "optimize_only":
                from density_model import optimize_asym

                theta_opt = optimize_asym(
                    model, z_fit, cnt_fit, dz_kpc, spline, theta0=theta0
                )
                per_bin_zsun_final.append(float(theta_opt[1]))
                per_bin_zsun_final_lo_l.append(0.0)
                per_bin_zsun_final_hi_l.append(0.0)
            else:
                _, flat = run_mcmc_asym(
                    model,
                    z_fit,
                    cnt_fit,
                    dz_kpc,
                    spline,
                    n_walkers=args.mcmc_walkers,
                    n_burn=args.mcmc_burn,
                    n_steps=args.mcmc_steps,
                    seed=args.seed + j,
                    theta0=theta0,
                    paper_chain_protocol=paper_chain_protocol,
                )
                z_samples = flat[:, 1]
                med = float(np.median(z_samples))
                lo = float(np.percentile(z_samples, 16))
                hi = float(np.percentile(z_samples, 84))
                per_bin_zsun_final.append(med)
                per_bin_zsun_final_lo_l.append(med - lo)
                per_bin_zsun_final_hi_l.append(hi - med)
        per_bin_zsun_final = np.array(per_bin_zsun_final)
        per_bin_zsun_final_lo = np.array(per_bin_zsun_final_lo_l)
        per_bin_zsun_final_hi = np.array(per_bin_zsun_final_hi_l)
        final_mean, final_err = _bootstrap_median(
            per_bin_zsun_final,
            n_boot=args.bootstrap_n_final,
            seed=args.seed + 7,
            protocol=args.bootstrap_protocol,
        )

    common_meta = {
        "n_colour_bins": int(len(per_bin_zsun_pre)),
        "units": "pc",
        "mcmc_protocol": args.mcmc_protocol,
        "mcmc_walkers": int(args.mcmc_walkers),
        "mcmc_steps": int(args.mcmc_steps),
        "mcmc_burn": int(0 if paper_chain_protocol else args.mcmc_burn),
        "bootstrap_protocol": args.bootstrap_protocol,
        "asymmetry_correction": args.asymmetry_correction_iteration,
    }

    # ASTRA convention: each `metric` output is its own JSON keyed on output id
    # (`results/<universe>/<output_id>.json`). Splitting `zsun.json` into
    # `zsun_preliminary.json` and `zsun_iterated.json` lets Lightcone mark each
    # output materialized cleanly instead of one shared artifact masking the
    # other. The preliminary file is the minimal {value, error, …meta}; the
    # iterated file additionally carries the per-bin diagnostic vectors that
    # downstream scripts (asymmetry plot, summary plot, summarize) consume.
    preliminary_path = out_dir / "zsun_preliminary.json"
    iterated_path = out_dir / "zsun_iterated.json"
    preliminary_path.write_text(
        json.dumps(
            {
                "value": pre_mean,
                "error": pre_err,
                "bootstrap_n": int(args.bootstrap_n_preliminary),
                **common_meta,
            },
            indent=2,
        )
    )
    iterated_path.write_text(
        json.dumps(
            {
                "value": final_mean,
                "error": final_err,
                "value_preliminary": pre_mean,
                "error_preliminary": pre_err,
                "per_bin_brmin": per_bin_brmin.tolist(),
                "per_bin_values_preliminary": per_bin_zsun_pre.tolist(),
                "per_bin_err_lo_preliminary": per_bin_zsun_pre_lo.tolist(),
                "per_bin_err_hi_preliminary": per_bin_zsun_pre_hi.tolist(),
                "per_bin_values_final": per_bin_zsun_final.tolist(),
                "per_bin_err_lo_final": per_bin_zsun_final_lo.tolist(),
                "per_bin_err_hi_final": per_bin_zsun_final_hi.tolist(),
                "bootstrap_n_preliminary": int(args.bootstrap_n_preliminary),
                "bootstrap_n_final": int(args.bootstrap_n_final),
                **common_meta,
            },
            indent=2,
        )
    )

    # Sidecar: per-bin debug CSV ("what did we fit, on what grid, with what?").
    debug_rows = []
    for j, (idx, br_min, centres, cnt, dz_kpc, lim_low, lim_high) in enumerate(
        zip(
            per_bin_idx,
            per_bin_brmin.tolist(),
            per_bin_centres,
            per_bin_counts,
            per_bin_dz,
            per_bin_lim_low,
            per_bin_lim_high,
        )
    ):
        fit_mask = np.abs(centres) > lim_low
        n_fit = int(fit_mask.sum())
        n_zero_in_fit = int(((cnt == 0) & fit_mask).sum())
        debug_rows.append(
            {
                "index": int(idx),
                "br_min": float(br_min),
                "lim_low_kpc": float(lim_low),
                "lim_high_kpc": float(lim_high),
                "dz_kpc": float(dz_kpc),
                "n_hist_bins": int(centres.size),
                "n_fit_bins": n_fit,
                "n_zero_bins_in_fit": n_zero_in_fit,
                "n_stars_in_z_helio": int(per_bin_zhelio[j].size),
                "prelim_z_pc": float(per_bin_zsun_pre[j]),
                "prelim_err_lo_pc": float(per_bin_zsun_pre_lo[j]),
                "prelim_err_hi_pc": float(per_bin_zsun_pre_hi[j]),
                "final_z_pc": float(per_bin_zsun_final[j]),
                "final_err_lo_pc": float(per_bin_zsun_final_lo[j]),
                "final_err_hi_pc": float(per_bin_zsun_final_hi[j]),
                "mcmc_protocol": args.mcmc_protocol,
                "bootstrap_protocol": args.bootstrap_protocol,
                "asymmetry_correction": args.asymmetry_correction_iteration,
            }
        )
    debug_df = pd.DataFrame(debug_rows)
    debug_df.to_csv(out_dir / "zsun_debug_by_bin.csv", index=False)

    if combined_profile is not None:
        rows = []
        for j, zk in enumerate(combined_profile.abs_z):
            rows.append(
                {
                    "z_abs_kpc": float(zk),
                    "A_prelim_fit": float(combined_profile.asymmetry[j]),
                    "A_prelim_err": float(combined_profile.sigma_asym[j]),
                    "A_err_source": "bootstrap_std_of_medians",
                }
            )
        pd.DataFrame(rows).to_csv(out_dir / "zsun_asymmetry_for_fit.csv", index=False)

        # Final published-style asymmetry profile after the iterated z_sun is known.
        per_bin_profiles_final = [
            per_bin_asymmetry(
                z_helio_kpc=zh,
                lim_low_kpc=lo,
                lim_high_kpc=hi,
                z_sun_pc=final_mean,
                binw_kpc=dz,
            )
            for zh, lo, hi, dz in zip(
                per_bin_zhelio, per_bin_lim_low, per_bin_lim_high, per_bin_dz
            )
        ]
        combined_final = combine_asymmetry(
            per_bin_profiles_final,
            n_bootstrap=args.bootstrap_n_final,
            seed=args.seed + 13,
            bootstrap_protocol=args.bootstrap_protocol,
        )
        rows_final = []
        for j, zk in enumerate(combined_final.abs_z):
            rows_final.append(
                {
                    "z_abs_kpc": float(zk),
                    "A_final": float(combined_final.asymmetry[j]),
                    "A_final_err": float(combined_final.sigma_asym[j]),
                }
            )
        pd.DataFrame(rows_final).to_csv(out_dir / "zsun_asymmetry_final.csv", index=False)

    # Paper Fig 5 (zsun.pdf): per-bin z_sun before vs after asymmetry correction.
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    # Paper Fig 5 caption: "triangles indicate the original best fit values and the
    # points show the best fit when accounting for the asymmetry in the number counts".
    ax.plot(per_bin_brmin, per_bin_zsun_final, "k-", marker="o", ms=6, label="asym-corrected")
    ax.errorbar(
        per_bin_brmin,
        per_bin_zsun_final,
        yerr=[per_bin_zsun_final_lo, per_bin_zsun_final_hi],
        marker="None", ls="None", alpha=0.8, capsize=2.0, color="C0",
    )
    if args.asymmetry_correction_iteration != "single_pass":
        ax.plot(per_bin_brmin, per_bin_zsun_pre, "k:", marker="^", ms=8, label="preliminary")
        ax.errorbar(
            per_bin_brmin,
            per_bin_zsun_pre,
            yerr=[per_bin_zsun_pre_lo, per_bin_zsun_pre_hi],
            marker="None", ls="None", alpha=0.8, capsize=2.0, color="C1",
        )
    ax.set_xlabel(r"$G_{BP}-G_{RP}$")
    ax.set_ylabel(r"$z_\odot\,(\mathrm{pc})$")
    ax.set_xlim(0.6, 2.2)
    ax.set_ylim(5, 30)
    # Paper Fig 5 has no legend — series are distinguished by marker shape
    # per the caption (triangles = preliminary, points = asym-corrected).
    fig.tight_layout()
    fig.savefig(out_dir / "zsun_per_bin.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Sidecar with the combined A profile and spline evaluation for plot reuse.
    if args.asymmetry_correction_iteration == "iterate":
        sidecar = out_dir / "zsun_corrected_counts.h5"
        grid = np.linspace(0.05, 2.0, 400)
        with h5py.File(sidecar, "w") as f:
            f.attrs["z_sun_pc"] = final_mean
            f.attrs["z_sun_pc_preliminary"] = pre_mean
            f.create_dataset("za_centres_kpc", data=combined_profile.abs_z)
            f.create_dataset("za_mean", data=combined_profile.asymmetry)
            f.create_dataset("za_err", data=combined_profile.sigma_asym)
            f.create_dataset("spline_eval_grid", data=grid)
            f.create_dataset("spline_eval", data=spline(grid))

    print(
        f"Wrote {preliminary_path} and {iterated_path}.  "
        f"preliminary z_sun = {pre_mean:.2f} ± {pre_err:.2f} pc;  "
        f"final z_sun = {final_mean:.2f} ± {final_err:.2f} pc  "
        f"(target: 20.8 ± 0.3 pc)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
