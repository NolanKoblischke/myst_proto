"""Coordinate transform for the V_z arm.

Take (RA, Dec, μα*, μδ, RV, parallax) → Galactic (V_x, V_y, V_z) using galpy's
coordinate utilities, then add W_sun to convert to the Galactic rest frame.

Decisions consumed:
  - ``w_sun_value``: km/s constant added to V_z to put it in the Galactic rest frame
  - ``vz_running_median_bins``: bin layout for the smoothed V_z(z) profile
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cli_args import W_SUN_KMS


def vz_galactic(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    pmra_mas_yr: np.ndarray,
    pmdec_mas_yr: np.ndarray,
    radial_velocity_kms: np.ndarray,
    distance_kpc: np.ndarray,
    w_sun_value: str,
) -> np.ndarray:
    """Return V_z in km/s after adding the chosen W_sun.

    Sign convention (matches galpy + paper): positive z toward Galactic North.
    """
    # galpy.util.coords.vrpmllpmbb_to_vxvyvz wants (vr, pml*, pmb, l, b, d) with pml* = mu_l*cos(b).
    # Convert (RA, Dec, μα*, μδ) to (l, b, μl*, μb) first.
    from galpy.util.coords import pmrapmdec_to_pmllpmbb, radec_to_lb, vrpmllpmbb_to_vxvyvz

    lb = radec_to_lb(ra_deg, dec_deg, degree=True, epoch=2000.0)
    l_deg = lb[:, 0]
    b_deg = lb[:, 1]
    pmll_pmbb = pmrapmdec_to_pmllpmbb(
        pmra_mas_yr, pmdec_mas_yr, ra_deg, dec_deg, degree=True, epoch=2000.0
    )
    pmll = pmll_pmbb[:, 0]
    pmbb = pmll_pmbb[:, 1]

    vxyz = vrpmllpmbb_to_vxvyvz(
        radial_velocity_kms,
        pmll,
        pmbb,
        l_deg,
        b_deg,
        distance_kpc,
        XYZ=False,
        degree=True,
    )
    vz = vxyz[:, 2]
    return vz + W_SUN_KMS[w_sun_value]


def cylinder_filter(distance_kpc: np.ndarray, b_deg: np.ndarray, radius_pc: float) -> np.ndarray:
    """Return mask: stars within ``radius_pc`` cylinder around the Sun (1/parallax * cos(b))."""
    radius_kpc = radius_pc / 1000.0
    return distance_kpc * np.cos(np.radians(b_deg)) < radius_kpc


@dataclass
class RunningMedian:
    z_kpc: np.ndarray
    vz_median: np.ndarray
    vz_lo: np.ndarray   # 16th percentile / sqrt(n) style band
    vz_hi: np.ndarray
    n_per_bin: np.ndarray


def running_median_vz(
    z_kpc: np.ndarray,
    vz_kms: np.ndarray,
    vz_running_median_bins: str,
    z_max_kpc: float = 3.0,
) -> RunningMedian:
    """Compute the V_z running median per universe's bin layout."""
    finite = np.isfinite(z_kpc) & np.isfinite(vz_kms)
    z = z_kpc[finite]
    v = vz_kms[finite]

    if vz_running_median_bins == "variable_25_100pc":
        edges_inner = np.arange(-0.5, 0.5 + 0.025, 0.025)
        edges_outer_neg = np.arange(-z_max_kpc, -0.5, 0.1)
        edges_outer_pos = np.arange(0.5 + 0.1, z_max_kpc + 0.1, 0.1)
        edges = np.concatenate([edges_outer_neg, edges_inner, edges_outer_pos])
    elif vz_running_median_bins == "fixed_50pc":
        edges = np.arange(-z_max_kpc, z_max_kpc + 0.05, 0.05)
    elif vz_running_median_bins == "count_based_running_median":
        order = np.argsort(z)
        z_sorted = z[order]
        v_sorted = v[order]
        n_per = max(int(len(z_sorted) // 80), 200)
        starts = np.arange(0, len(z_sorted) - n_per + 1, max(n_per // 4, 1))
        z_centres = np.array([np.median(z_sorted[s : s + n_per]) for s in starts])
        v_meds = np.array([np.median(v_sorted[s : s + n_per]) for s in starts])
        v_lo = np.array([np.percentile(v_sorted[s : s + n_per], 16) for s in starts])
        v_hi = np.array([np.percentile(v_sorted[s : s + n_per], 84) for s in starts])
        n_arr = np.full(len(starts), n_per, dtype=int)
        return RunningMedian(z_centres, v_meds, v_lo, v_hi, n_arr)
    else:
        raise ValueError(f"Unknown vz_running_median_bins: {vz_running_median_bins}")

    centres = 0.5 * (edges[:-1] + edges[1:])
    meds = np.full(len(centres), np.nan)
    lo = np.full(len(centres), np.nan)
    hi = np.full(len(centres), np.nan)
    n_arr = np.zeros(len(centres), dtype=int)
    idx = np.digitize(z, edges) - 1
    for i in range(len(centres)):
        in_bin = v[idx == i]
        n_arr[i] = in_bin.size
        if in_bin.size >= 5:
            meds[i] = float(np.median(in_bin))
            lo[i] = float(np.median(in_bin) - np.std(in_bin) / np.sqrt(in_bin.size))
            hi[i] = float(np.median(in_bin) + np.std(in_bin) / np.sqrt(in_bin.size))
    return RunningMedian(centres, meds, lo, hi, n_arr)
