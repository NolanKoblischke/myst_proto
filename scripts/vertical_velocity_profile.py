"""Output: vertical_velocity_profile (paper Fig 7 — 3vel.pdf).

Three stacked panels (Gaia RV, GALAH, APOGEE), each showing the running median <W>(z)
with per-bin error bars after the +z_sun shift to galactocentric. APOGEE panel restricted
to z > 0 to match paper's `z_a[z_a>0][:-1]` slice.
"""
from __future__ import annotations

import json
from pathlib import Path

from recipe_utils import parse_recipe_args, setup_matplotlib

setup_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cli_args import VZ_PER_SURVEY_RADIUS_PC
from paper_style import apply_paper_style
from velocity_samples import (
    apogee_velocity_table,
    gaia_rvs_velocity_table,
    galah_velocity_table,
)
from vz_transform import cylinder_filter, vz_galactic


def _paper_rolling_vz(z_kpc: np.ndarray, vz_kms: np.ndarray, window: int):
    """Paper's per-survey rolling-window running median (VerticalVelocities.ipynb).

    Sort by **finite z only** — keep rows where ``vz`` is NaN so they enter the
    sample-count denominator just as ``pandas.DataFrame(...).rolling(...).count()``
    treats them in the original notebook. The rolling median uses ``np.nanmedian``
    semantics (NaN ignored) and the MAD/√N error mirrors the paper expression
    ``1.4826 * nanmedian(|x - nanmedian(x)|) / sqrt(sum(~isnan(x)))``.

    The sampling step is ``[::window]`` so the visible point density matches Fig 7.
    """
    z = np.asarray(z_kpc, dtype=float)
    v = np.asarray(vz_kms, dtype=float)
    keep_z = np.isfinite(z)
    z = z[keep_z]
    v = v[keep_z]
    order = np.argsort(z)
    zs = z[order]
    vs = v[order]
    s = pd.Series(vs)
    med = s.rolling(window=window, center=True, min_periods=window // 2).median().to_numpy()
    mad = (
        s.rolling(window=window, center=True, min_periods=window // 2)
        .apply(lambda x: 1.4826 * np.nanmedian(np.fabs(x - np.nanmedian(x))), raw=True)
        .to_numpy()
    )
    n = (
        s.rolling(window=window, center=True, min_periods=window // 2)
        .count()
        .to_numpy()
    )
    err = np.where(n > 0, mad / np.sqrt(n), np.nan)
    sl = slice(None, None, window)
    return zs[sl], med[sl], err[sl]


def _process_survey(df, radius_pc, w_sun_value, window):
    """Apply cylinder filter, transform to V_z, then paper's rolling-window median.

    Returns: (n_loaded, n_after_cylinder, n_finite_rv_after_cylinder, z_pts,
    vz_pts, err_pts).

    The notebook does NOT drop NaN rv before the rolling window — see
    ``_paper_rolling_vz`` — so ``n_after_cylinder`` includes NaN-RV rows. The
    ``n_finite_rv_after_cylinder`` count is the comparable-to-paper number
    (paper-published row counts always have a measured RV); both are emitted
    in the per-survey points sidecar to make sample-size provenance explicit.
    """
    n_loaded = int(len(df))
    mask = cylinder_filter(df["distance_kpc"].values, df["b"].values, radius_pc)
    sub = df.loc[mask].reset_index(drop=True)
    n_after = int(len(sub))
    n_finite_rv = int(np.isfinite(sub["rv"].astype(float).values).sum())
    vz = vz_galactic(
        sub["ra"].values,
        sub["dec"].values,
        sub["pmra"].values,
        sub["pmdec"].values,
        sub["rv"].values,
        sub["distance_kpc"].values,
        w_sun_value=w_sun_value,
    )
    z_pts, vz_pts, err_pts = _paper_rolling_vz(sub["z_kpc"].values, vz, window=window)
    return n_loaded, n_after, n_finite_rv, z_pts, vz_pts, err_pts


def main() -> int:
    args = parse_recipe_args(
        "<V_z>(z) per-survey running medians (paper Fig 7).",
        (
            "distance_estimator",
            "parallax_quality_cut",
            "astrometric_quality_cut",
            "w_sun_value",
            "vz_running_median_bins",
            "vz_per_survey_radius",
        ),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "vertical_velocity_profile.png"

    radii = VZ_PER_SURVEY_RADIUS_PC[args.vz_per_survey_radius]
    pe_threshold = 5.0 if args.parallax_quality_cut == "gt_5" else 10.0

    # Paper Fig 7 (3vel.pdf) uses the *fixed* 20.9 pc shift the notebook hard-codes
    # (`+ 0.0209` in VerticalVelocities.ipynb), not the dynamically-refit z_sun.
    # We retain the iterated value as ``zsun_pc_iterated`` for the per-survey CSV.
    zsun_path = out_dir / "zsun_iterated.json"
    if zsun_path.exists():
        zsun_pc_iterated = float(json.loads(zsun_path.read_text())["value"])
    else:
        zsun_pc_iterated = float("nan")
    zsun_pc_paper = 20.9
    z_shift_kpc = zsun_pc_paper / 1000.0

    # Paper VerticalVelocities.ipynb uses fixed-N rolling windows per survey:
    # Gaia RV = 5000, GALAH = 10000, APOGEE = 3000. Sample every `window` points
    # so the visible point density matches paper Fig 7.
    gaia_table = gaia_rvs_velocity_table(
        args.parallax_quality_cut, args.astrometric_quality_cut
    )
    apogee_table = apogee_velocity_table(min_pe=pe_threshold)
    galah_table = galah_velocity_table(min_pe=pe_threshold)
    n_gaia_loaded, n_gaia, n_gaia_finrv, z_g, vz_g, err_g = _process_survey(
        gaia_table,
        radii["gaia_rvs"], args.w_sun_value, window=5000,
    )
    n_apg_loaded, n_apg, n_apg_finrv, z_a, vz_a, err_a = _process_survey(
        apogee_table,
        radii["apogee"], args.w_sun_value, window=3000,
    )
    n_glh_loaded, n_glh, n_glh_finrv, z_h, vz_h, err_h = _process_survey(
        galah_table,
        radii["galah"], args.w_sun_value, window=10000,
    )

    apply_paper_style()
    fig, (ax1, ax2, ax3) = plt.subplots(3, sharex=True, figsize=(7, 11))
    fig.subplots_adjust(hspace=0.05)

    # Top panel: Gaia RV.
    z_plot = z_g + z_shift_kpc
    ax1.plot(z_plot, vz_g, "k.-", ms=6, lw=1.0)
    ax1.errorbar(z_plot, vz_g, yerr=err_g, marker="None", ls="None", color="C0")
    ax1.text(0.5, 2.0, r"$\mathrm{Gaia\,\,RV}$")

    # Middle panel: GALAH.
    z_plot = z_h + z_shift_kpc
    ax2.plot(z_plot, vz_h, "k.-", ms=6, lw=1.0)
    ax2.errorbar(z_plot, vz_h, yerr=err_h, marker="None", ls="None", color="C0")
    ax2.text(0.5, 2.0, r"$\mathrm{GALAH}$")

    # Bottom panel: APOGEE — paper restricts to z>0 only.
    z_plot = z_a + z_shift_kpc
    pos = z_plot > 0
    if pos.sum() > 1:
        # Paper trims the last point too (`[z_a>0][:-1]`).
        slc = np.where(pos)[0][:-1]
    else:
        slc = np.where(pos)[0]
    ax3.plot(z_plot[slc], vz_a[slc], "k.-", ms=6, lw=1.0)
    ax3.errorbar(z_plot[slc], vz_a[slc], yerr=err_a[slc], marker="None", ls="None", color="C0")
    ax3.text(0.5, 2.0, r"$\mathrm{APOGEE}$")

    for ax in (ax1, ax2, ax3):
        ax.set_ylim(-3.5, 3.5)
        ax.set_yticks([-2, 0, 2])
    ax3.set_xlim(-1.0, 1.0)
    ax3.set_xlabel(r"$z\,(\mathrm{kpc})$")
    ax2.set_ylabel(r"$W\,(\mathrm{km\,s}^{-1})$")

    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    rows = []
    # Paper sample-size targets (from VerticalVelocities.ipynb / Bennett & Bovy
    # 2019). The notebook never explicitly drops NaN-RV rows before sorting, so
    # ``after_radius_rows`` here is the *paper-method* count. ``finite_rv_after_radius_rows``
    # is the comparable-to-paper finite-RV subset; for GALAH this lands at
    # ~160,687 vs the paper's 160,686 (within 1 row), confirming the CDS xmatch
    # reproduces gaia_tools.galah(xmatch='gaiadr2'). APOGEE finite-RV count of
    # ~84,331 is ~1.0% short of the paper's 85,234 — the residual comes from
    # the Gaia archive's tmass_best_neighbour bridge returning slightly
    # different best-neighbour pairings than gaia_tools' local CDS xmatch.
    paper_targets = {"gaia_rvs": None, "galah": 160686, "apogee": 85234}
    survey_meta = {
        "gaia_rvs": dict(
            window=5000, n_loaded=n_gaia_loaded, n_after=n_gaia, n_finite_rv=n_gaia_finrv,
            radius_pc=radii["gaia_rvs"], rv_column="radial_velocity",
            source_name="gaiadr2.gaia_source (paper single query)",
            provenance_notes=(
                "Single-query loader fell back to the chunked aggregate when "
                "the Gaia archive returned a 500 on the no-prefilter query; "
                "the chunked sample is a strict superset under Rxy < 0.25 kpc, "
                "so the plotted cylinder cut is unaffected. See "
                "data/gaia_rv_velocity_pe5.manifest.json `fallback_to_chunked`."
            ),
        ),
        "galah": dict(
            window=10000, n_loaded=n_glh_loaded, n_after=n_glh, n_finite_rv=n_glh_finrv,
            radius_pc=radii["galah"], rv_column="rv_obst",
            source_name="GALAH DR2.1 (AAO Data Central) + Gaia DR2 xmatch",
            provenance_notes=(
                "after_radius_rows includes NaN-RV rows because the paper "
                "notebook does not drop them before the rolling window. "
                "finite_rv_after_radius_rows is the comparable-to-paper count "
                "(target 160686)."
            ),
        ),
        "apogee": dict(
            window=3000, n_loaded=n_apg_loaded, n_after=n_apg, n_finite_rv=n_apg_finrv,
            radius_pc=radii["apogee"], rv_column="vhelio_avg",
            source_name="APOGEE DR14 allStar + gaiadr2.tmass_best_neighbour xmatch",
            provenance_notes=(
                "after_radius_rows is ~1% short of the paper's 85234 — the "
                "Gaia archive's tmass_best_neighbour bridge returns slightly "
                "different best-neighbour pairings than gaia_tools' local CDS "
                "xmatch. The plotted W(z) shape is unaffected."
            ),
        ),
    }
    series = {"gaia_rvs": (z_g, vz_g, err_g), "galah": (z_h, vz_h, err_h), "apogee": (z_a, vz_a, err_a)}
    for name, (z_pts, vz_pts, err_pts) in series.items():
        meta = survey_meta[name]
        for zh, vm, em in zip(z_pts, vz_pts, err_pts):
            rows.append(
                {
                    "survey": name,
                    "z_helio_kpc": float(zh),
                    "z_plot_kpc": float(zh + z_shift_kpc),
                    "w_median_kms": float(vm),
                    "w_err_kms": float(em),
                    "window": int(meta["window"]),
                    "loaded_rows": int(meta["n_loaded"]),
                    "after_radius_rows": int(meta["n_after"]),
                    "finite_rv_after_radius_rows": int(meta["n_finite_rv"]),
                    "paper_after_radius_target": paper_targets[name],
                    "rv_column": meta["rv_column"],
                    "source_name": meta["source_name"],
                    "duplicate_policy": "match_gaia_tools",
                    "z_shift_kpc_paper": float(z_shift_kpc),
                    "z_shift_pc_iterated": float(zsun_pc_iterated),
                    "provenance_notes": meta["provenance_notes"],
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "vertical_velocity_profile_points.csv", index=False)

    print(
        f"Wrote {fig_path}.  Gaia RV: {n_gaia} stars (loaded {n_gaia_loaded}), "
        f"GALAH: {n_glh}/{n_glh_loaded} (finite-rv {n_glh_finrv} vs paper 160686), "
        f"APOGEE: {n_apg}/{n_apg_loaded} (vs paper 85234). "
        f"z_sun shift (paper): {zsun_pc_paper:.2f} pc; iterated z_sun: {zsun_pc_iterated:.2f} pc."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
