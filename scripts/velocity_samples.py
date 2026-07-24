"""Shared preparation of Gaia RVS, APOGEE, and GALAH velocity samples."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import (
    load_apogee_with_gaia_astrometry,
    load_galah_original_with_gaia_astrometry,
    load_gaia_rv_sample,
    load_gaia_rv_sample_for_velocity,
)
from vz_transform import cylinder_filter


def parallax_quality_id(min_pe: float) -> str:
    return "gt_5" if min_pe <= 5.0 else "gt_10"


def abs_g_from_parallax(parallax_mas: np.ndarray, g_mag: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -5.0 * np.log10(1000.0 / parallax_mas) + 5.0 + g_mag


def _finite_cmd_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    bp_rp = df["bp_rp"].values
    mg = abs_g_from_parallax(df["parallax"].values, df["phot_g_mean_mag"].values)
    finite = np.isfinite(bp_rp) & np.isfinite(mg)
    return bp_rp[finite], mg[finite]


def _radius_filter(df: pd.DataFrame, radius_pc: float) -> pd.DataFrame:
    mask = cylinder_filter(df["distance_kpc"].values, df["b"].values, radius_pc)
    return df.loc[mask].reset_index(drop=True)


def gaia_rvs_chunked_table(
    parallax_quality_cut: str,
    astrometric_quality_cut: str,
    radius_pc: float | None = None,
) -> pd.DataFrame:
    df = load_gaia_rv_sample(parallax_quality_cut, astrometric_quality_cut)
    return _radius_filter(df, radius_pc) if radius_pc is not None else df


def gaia_rvs_cmd_xy(
    parallax_quality_cut: str,
    astrometric_quality_cut: str,
    radius_pc: float,
) -> tuple[np.ndarray, np.ndarray]:
    return _finite_cmd_xy(
        gaia_rvs_chunked_table(parallax_quality_cut, astrometric_quality_cut, radius_pc)
    )


def galah_cmd_xy(min_pe: float, radius_pc: float) -> tuple[np.ndarray, np.ndarray]:
    df = load_galah_original_with_gaia_astrometry(
        parallax_quality_cut=parallax_quality_id(min_pe)
    )
    return _finite_cmd_xy(_radius_filter(df, radius_pc))


def apogee_cmd_xy(min_pe: float, radius_pc: float) -> tuple[np.ndarray, np.ndarray] | None:
    df = load_apogee_with_gaia_astrometry(
        parallax_quality_cut=parallax_quality_id(min_pe)
    )
    if "bp_rp" not in df.columns or "phot_g_mean_mag" not in df.columns:
        return None
    return _finite_cmd_xy(_radius_filter(df, radius_pc))


def gaia_rvs_velocity_table(
    parallax_quality_cut: str,
    astrometric_quality_cut: str | None = None,
) -> pd.DataFrame:
    # ``astrometric_quality_cut`` is accepted for call-site symmetry; the paper
    # velocity table intentionally ignores it.
    _ = astrometric_quality_cut
    df = load_gaia_rv_sample_for_velocity(parallax_quality_cut)
    out = pd.DataFrame(
        {
            "ra": df["ra"].values,
            "dec": df["dec"].values,
            "b": df["b"].values,
            "pmra": df["pmra"].values,
            "pmdec": df["pmdec"].values,
            "rv": df["radial_velocity"].values,
            "distance_kpc": df["distance_kpc"].values,
            "z_kpc": df["z_obs_kpc"].values,
        }
    )
    out["survey"] = "gaia_rvs"
    return out


def apogee_velocity_table(min_pe: float = 5.0) -> pd.DataFrame:
    df = load_apogee_with_gaia_astrometry(
        parallax_quality_cut=parallax_quality_id(min_pe)
    )
    sub = _positive_parallax_quality(df, min_pe)
    out = pd.DataFrame(
        {
            "ra": sub["ra"].astype(float).values,
            "dec": sub["dec"].astype(float).values,
            "b": sub["b"].astype(float).values,
            "pmra": sub["pmra"].astype(float).values,
            "pmdec": sub["pmdec"].astype(float).values,
            "rv": sub["vhelio_avg"].astype(float).values,
            "distance_kpc": sub["distance_kpc"].astype(float).values,
            "z_kpc": sub["z_obs_kpc"].astype(float).values,
        }
    )
    out["survey"] = "apogee"
    return out


def galah_velocity_table(min_pe: float = 5.0) -> pd.DataFrame:
    df = load_galah_original_with_gaia_astrometry(
        parallax_quality_cut=parallax_quality_id(min_pe)
    )
    sub = _positive_parallax_quality(df, min_pe)
    out = pd.DataFrame(
        {
            "ra": sub["ra"].astype(float).values,
            "dec": sub["dec"].astype(float).values,
            "b": sub["b"].astype(float).values,
            "pmra": sub["pmra"].astype(float).values,
            "pmdec": sub["pmdec"].astype(float).values,
            "rv": sub["rv_obst"].astype(float).values,
            "distance_kpc": sub["distance_kpc"].astype(float).values,
            "z_kpc": sub["z_obs_kpc"].astype(float).values,
        }
    )
    out["survey"] = "galah"
    return out


def _positive_parallax_quality(df: pd.DataFrame, min_pe: float) -> pd.DataFrame:
    plx = df["parallax"].astype(float).values
    plx_err = df["parallax_error"].astype(float).values
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = plx / plx_err
    keep = np.isfinite(plx) & (plx > 0) & np.isfinite(pe) & (pe > min_pe)
    return df.loc[keep].reset_index(drop=True)
