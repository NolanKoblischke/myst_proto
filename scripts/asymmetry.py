"""North/South number-count asymmetry — paper-faithful per-star implementation.

Bennett & Bovy (2019) Section 3 / `morganb-phys/VWaves-GaiaDR2`:

  1. Per colour bin, shift each star's heliocentric z by z_sun → z_galactic; histogram
     on a 25-pc grid that's symmetric about z_galactic = 0 with span ±round(lim_high, 2).
     Mirror pairs are exact, so A = (n+ − n−)/(n+ + n−) has no pre-binning artifact.
  2. Drop the inner |z| < lim_low (paper's `calc_lim`) — bright apparent-mag cut makes
     those bins incomplete.
  3. Combine across colour bins by mean per |z| bin on the paper's variable-width |z|
     edges (NumberCount.ipynb cell ~74).
  4. Build an interpolating cubic spline through the combined values for use in the
     asymmetry-aware likelihood (no smoothing — paper uses `CubicSpline(mid, A_b)`).

For convenience the heliocentric pre-binned histogram path used by older scripts is
retained as `compute_asymmetry`, but it carries the binning-artifact bias documented in
`COMPARISON_TO_ORIGINAL_REPO_2026-04-28.md`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline


# Paper's variable-width |z| bin edges (NumberCount.ipynb cell ~74).
PAPER_ZA_EDGES = np.concatenate(
    [
        np.arange(0.0, 0.64, 0.04),
        np.arange(0.66, 0.97, 0.06),
        np.arange(1.04, 1.30, 0.08),
        np.arange(1.40, 2.10, 0.12),
    ]
)


@dataclass
class AsymmetryProfile:
    abs_z: np.ndarray
    asymmetry: np.ndarray
    sigma_asym: np.ndarray
    n_plus: np.ndarray | None = None
    n_minus: np.ndarray | None = None


@dataclass
class ProfileAsymmetryBundle:
    per_bin_profiles: list[AsymmetryProfile]
    per_bin_brmin: list[float]
    combined: AsymmetryProfile


def calc_lim(
    m_bright: float,
    m_faint: float,
    m_app_min: float = 7.0,
    m_app_max: float = 17.0,
    cyl_radius_kpc: float = 0.25,
    z_max_kpc: float = 2.08,
) -> tuple[float, float]:
    """Paper's `misc.py::calc_lim`. Returns (lim_low_kpc, lim_high_kpc).

    lim_low: closest distance still inside the bright apparent-mag cut.
    lim_high: capped at z_max; for the faint cut, deconvolved through the cylinder radius
              ``sqrt(d_far**2 - r**2)``.
    """
    mg = np.array([[m_app_min], [m_app_max]])
    Mg = np.array([m_bright, m_faint])
    d = 10.0 ** ((mg - Mg) / 5.0 - 2.0)  # shape (2, 2): rows are app-mag, cols are abs-mag
    lim_low = float(np.max(d[0]))
    d_far = float(np.min(d[1]))
    lim_high = float(min(np.sqrt(max(d_far ** 2 - cyl_radius_kpc ** 2, 0.0)), z_max_kpc))
    return lim_low, lim_high


def per_bin_asymmetry(
    z_helio_kpc: np.ndarray,
    lim_low_kpc: float,
    lim_high_kpc: float,
    z_sun_pc: float,
    binw_kpc: float = 0.025,
) -> AsymmetryProfile:
    """Paper's ``misc.py::calc_A``. Per-star shift then histogram on a galactocentric grid
    symmetric about z=0 with ``binw_kpc`` resolution and span ``±round(lim_high, 2)``.

    Reproduces the original error-bar quirk: while the central asymmetry uses the
    shifted galactocentric histogram ``count``, the error bar uses the *unshifted*
    nonzero, completeness-cut histogram ``self.N``. ``calc_A`` reads:

        Asym = (count - count[::-1]) / (count + count[::-1])
        Asym_err = sqrt(2 * self.N * self.N[::-1] / (self.N + self.N[::-1])**3)

    so a star pair near ``|z|=lim_low`` can contribute to ``A`` but a different
    pair to ``Asym_err``.
    """
    z_arr = np.asarray(z_helio_kpc, dtype=float)
    z_gal = z_arr + z_sun_pc / 1000.0
    r = round(float(lim_high_kpc), 2)
    n_edges = max(int(round((2.0 * r) / binw_kpc)), 4)
    edges = np.linspace(-r, r, n_edges)
    counts, _ = np.histogram(z_gal, bins=edges)
    mid = 0.5 * (edges[:-1] + edges[1:])
    # `self.N` from misc.py: unshifted heliocentric histogram filtered to (mid != 0)
    # and (count != 0); used as the variance source for Asym_err.
    counts_unshifted, _ = np.histogram(z_arr, bins=edges)
    nz_mask = (mid != 0.0) & (counts_unshifted > 0)
    N_nz = counts_unshifted[nz_mask].astype(float)
    mid_nz = mid[nz_mask]
    cut_mask = np.abs(mid_nz) > lim_low_kpc
    N_used = N_nz[cut_mask]
    mid_used = mid_nz[cut_mask]
    N_rev = N_used[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma_paper = np.where(
            (N_used + N_rev) > 0,
            np.sqrt(2.0 * N_used * N_rev / np.maximum(N_used + N_rev, 1) ** 3),
            np.nan,
        )
    pos_paper = mid_used > 0
    sigma_paper = sigma_paper[pos_paper]

    mask = np.abs(mid) > lim_low_kpc
    counts_m = counts[mask].astype(float)
    mid_m = mid[mask]
    rev = counts_m[::-1]
    total = counts_m + rev
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(total > 0, (counts_m - rev) / total, np.nan)
    pos = mid_m > 0
    abs_pos = mid_m[pos]
    a_pos = a[pos]
    # Align the paper-style sigma onto the shifted-count abscissa: where the two
    # |z| arrays match, use the unshifted-N error; otherwise fall back to the
    # shifted-count Poisson error.
    sigma_aligned = np.full_like(a_pos, np.nan, dtype=float)
    rev_pos = rev[pos]
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma_shifted = np.where(
            (counts_m[pos] + rev_pos) > 0,
            np.sqrt(
                2.0 * counts_m[pos] * rev_pos
                / np.maximum(counts_m[pos] + rev_pos, 1) ** 3
            ),
            np.nan,
        )
    if sigma_paper.size > 0:
        for i, z_i in enumerate(abs_pos):
            j = int(np.argmin(np.abs(mid_used[pos_paper] - z_i)))
            if abs(mid_used[pos_paper][j] - z_i) < 0.5 * binw_kpc:
                sigma_aligned[i] = sigma_paper[j]
    sigma_aligned = np.where(np.isfinite(sigma_aligned), sigma_aligned, sigma_shifted)
    return AsymmetryProfile(
        abs_z=abs_pos,
        asymmetry=a_pos,
        sigma_asym=sigma_aligned,
    )


def combine_asymmetry(
    per_bin_profiles: Sequence[AsymmetryProfile],
    edges_kpc: np.ndarray = PAPER_ZA_EDGES,
    n_bootstrap: int = 10000,
    seed: int = 0,
    bootstrap_protocol: str = "paper_bug",
) -> AsymmetryProfile:
    """Median across colour bins per |z| bin, with bootstrap uncertainty.

    Paper's NumberCount.ipynb cell ~74: pool A values from all colour bins inside each
    variable-width |z| bin, take the MEDIAN; the published `A_b` value is the bootstrap
    mean of medians and `Aerr_b` is the bootstrap std of medians.

    Bin pooling matches the paper literally (``(zA > lower) * (zA < upper)``) — strict
    on both ends, not the half-open ``searchsorted(side="right")`` previously used. The
    last edge is closed because nothing is meant to land outside the grid.

    ``bootstrap_protocol="paper_bug"`` reproduces ``misc.py::bootstrap`` which uses
    ``random.randint(0, n-1)``; numpy's randint is exclusive on the high side so the
    last value of each bucket is silently excluded from every resample.
    """
    centres = 0.5 * (edges_kpc[:-1] + edges_kpc[1:])
    a_buckets: list[list[float]] = [[] for _ in centres]
    for prof in per_bin_profiles:
        if prof.abs_z.size == 0:
            continue
        for ai, zi in zip(prof.asymmetry, prof.abs_z):
            if not np.isfinite(ai):
                continue
            for k in range(len(centres)):
                if (zi > edges_kpc[k]) and (zi < edges_kpc[k + 1]):
                    a_buckets[k].append(float(ai))
                    break
    rng = np.random.default_rng(seed)
    a_central = np.full(len(centres), np.nan)
    a_err = np.full(len(centres), np.nan)
    for k, vals in enumerate(a_buckets):
        if len(vals) == 0:
            continue
        v = np.asarray(vals)
        if len(v) == 1:
            a_central[k] = float(v[0])
            continue
        high = len(v) - 1 if bootstrap_protocol == "paper_bug" else len(v)
        if high <= 0:
            a_central[k] = float(np.nanmedian(v))
            a_err[k] = 0.0
            continue
        idx_b = rng.integers(0, high, size=(n_bootstrap, len(v)))
        med_b = np.nanmedian(v[idx_b], axis=1)
        a_central[k] = float(np.mean(med_b))
        a_err[k] = float(np.std(med_b))
    return AsymmetryProfile(abs_z=centres, asymmetry=a_central, sigma_asym=a_err)


def smooth_asymmetry(profile: AsymmetryProfile) -> CubicSpline:
    """Interpolating cubic spline (paper: ``CubicSpline(mid, Asym_m)``)."""
    mask = np.isfinite(profile.asymmetry)
    x = profile.abs_z[mask]
    y = profile.asymmetry[mask]
    order = np.argsort(x)
    return CubicSpline(x[order], y[order], extrapolate=True)


def load_profile_asymmetry(
    profiles_path,
    z_sun_pc: float,
    n_bootstrap: int = 100000,
    seed: int = 0,
    bootstrap_protocol: str = "paper_bug",
) -> ProfileAsymmetryBundle:
    """Build per-bin and combined A(|z|) from ``number_count_profiles.h5``."""
    import h5py

    per_bin_profiles: list[AsymmetryProfile] = []
    per_bin_brmin: list[float] = []
    with h5py.File(profiles_path, "r") as f:
        bin_keys = sorted(k for k in f.keys() if k.startswith("bin_"))
        for k in bin_keys:
            grp = f[k]
            if "z_helio_kpc" not in grp:
                continue
            zh = grp["z_helio_kpc"][...].astype(np.float64)
            per_bin_profiles.append(
                per_bin_asymmetry(
                    z_helio_kpc=zh,
                    lim_low_kpc=float(grp.attrs["lim_low_kpc"]),
                    lim_high_kpc=float(grp.attrs["lim_high_kpc"]),
                    z_sun_pc=z_sun_pc,
                    binw_kpc=float(grp.attrs["dz_kpc"]),
                )
            )
            per_bin_brmin.append(float(grp.attrs["br_min"]))
    combined = combine_asymmetry(
        per_bin_profiles,
        n_bootstrap=n_bootstrap,
        seed=seed,
        bootstrap_protocol=bootstrap_protocol,
    )
    return ProfileAsymmetryBundle(per_bin_profiles, per_bin_brmin, combined)


# ----------------------------------------------------------------------------------------
# Legacy, pre-binned heliocentric path (kept for back-compat; carries binning artifact).
# ----------------------------------------------------------------------------------------


def compute_asymmetry(
    z_centres_kpc: np.ndarray,
    counts: np.ndarray,
    z_sun_pc: float,
) -> AsymmetryProfile:
    """Pre-binned heliocentric variant — biased near |z|=0 by the pre-binning mismatch
    described in COMPARISON_TO_ORIGINAL_REPO_2026-04-28.md. Use ``per_bin_asymmetry`` +
    ``combine_asymmetry`` for the paper-faithful per-star path.
    """
    z_gal = z_centres_kpc + z_sun_pc / 1000.0
    abs_z = np.abs(z_gal)
    sign = np.sign(z_gal)
    sign[sign == 0] = 1
    if len(z_centres_kpc) > 1:
        dz = float(np.median(np.diff(z_centres_kpc)))
    else:
        dz = 0.025
    abs_edges = np.arange(0.0, abs_z.max() + dz, dz)
    n_plus, _ = np.histogram(abs_z[sign > 0], bins=abs_edges, weights=counts[sign > 0])
    n_minus, _ = np.histogram(abs_z[sign < 0], bins=abs_edges, weights=counts[sign < 0])
    abs_centres = 0.5 * (abs_edges[:-1] + abs_edges[1:])
    total = n_plus + n_minus
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(total > 0, (n_plus - n_minus) / total, 0.0)
        sigma = np.where(
            total > 0,
            2.0 * np.sqrt(n_plus * n_minus / np.maximum(total, 1) ** 3),
            np.nan,
        )
    return AsymmetryProfile(
        abs_z=abs_centres,
        asymmetry=a,
        sigma_asym=sigma,
        n_plus=n_plus,
        n_minus=n_minus,
    )


def asymmetry_corrected_counts(
    z_centres_kpc: np.ndarray,
    counts: np.ndarray,
    z_sun_pc: float,
    smooth_a: CubicSpline,
) -> np.ndarray:
    """Legacy data-correction step (deprecated in favour of asymmetry-aware likelihood)."""
    z_gal = z_centres_kpc + z_sun_pc / 1000.0
    sign = np.sign(z_gal)
    sign[sign == 0] = 1
    a = smooth_a(np.abs(z_gal))
    factor = np.where(sign > 0, 1.0 + a, 1.0 - a)
    factor = np.where(np.abs(factor) < 0.05, np.sign(factor) * 0.05, factor)
    return counts / factor
