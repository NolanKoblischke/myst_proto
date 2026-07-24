"""Colour-bin geometry, MS-Gaussian fits, and per-bin absolute-magnitude windows.

Reads a Gaia number-count DataFrame (with `bp_rp` and `abs_g_mag` columns) and produces the
per-colour-bin selection windows used throughout the analysis.

Decisions consumed:
  - ``colour_bin_step``: 0.05 / 0.1 / 0.2 mag step from BP-RP = 0.7 to 2.1
  - ``magnitude_window_per_colour``: ±1.5 / ±2 / ±3 σ of the Gaussian fit to the MS peak
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from cli_args import COLOUR_BIN_HIGH, COLOUR_BIN_LOW, COLOUR_BIN_STEP, MAGNITUDE_WINDOW_SIGMA


@dataclass
class ColourBin:
    index: int
    br_min: float
    br_max: float
    mu: float          # Gaussian centre on M_G axis
    sigma: float       # Gaussian width on M_G axis
    m_bright: float    # bright (small) M_G cut at mu - k*sigma — used for `calc_lim`.
    m_faint: float     # faint  (large) M_G cut at mu + k*sigma — used for `calc_lim`.
    n_in_bin: int
    # The original ADQL queried Gaia with one-decimal absolute-magnitude cuts even
    # though `findbin` returned two-decimal values (NumberCount.ipynb cell 7). For
    # paper-exact mode we set ``m_*_query = round(m_*_fit, 1)`` and use the query
    # cuts in selection. ``m_*_fit`` is preserved for `calc_lim`.
    m_bright_query: float = 0.0
    m_faint_query: float = 0.0
    # Selection-rounding policy: "paper_one_decimal" for the literal paper, "none"
    # for direct ±2σ cuts in memory.
    selection_rounding_mode: str = "paper_one_decimal"
    # BP-RP interval policy on selection: matches Gaia ADQL ``BETWEEN`` (inclusive
    # both ends) when set to ``inclusive_between``; defaults to ``half_open`` when
    # the legacy in-memory cut is desired.
    bprp_interval_policy: str = "inclusive_between"

    @property
    def m_bright_fit(self) -> float:
        return self.m_bright

    @property
    def m_faint_fit(self) -> float:
        return self.m_faint


def colour_bin_edges(colour_bin_step: str) -> np.ndarray:
    step = COLOUR_BIN_STEP[colour_bin_step]
    # Use np.arange + small epsilon to keep COLOUR_BIN_HIGH inclusive at sensible step sizes.
    edges = np.arange(COLOUR_BIN_LOW, COLOUR_BIN_HIGH + 1e-9, step)
    return edges


def _gaussian(x, a, mu, sigma):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def fit_main_sequence_gaussian(abs_g_in_bin: np.ndarray) -> tuple[float, float]:
    """Loose Gaussian fit on a 0.1-mag histogram (legacy)."""
    if abs_g_in_bin.size < 50:
        med = float(np.nanmedian(abs_g_in_bin))
        mad = float(np.nanmedian(np.abs(abs_g_in_bin - med))) * 1.4826
        return med, max(mad, 0.1)

    bin_edges = np.arange(np.nanmin(abs_g_in_bin), np.nanmax(abs_g_in_bin) + 0.1, 0.1)
    counts, edges = np.histogram(abs_g_in_bin, bins=bin_edges)
    centres = 0.5 * (edges[:-1] + edges[1:])

    nz = counts > 0
    if nz.sum() < 5:
        med = float(np.nanmedian(abs_g_in_bin))
        mad = float(np.nanmedian(np.abs(abs_g_in_bin - med))) * 1.4826
        return med, max(mad, 0.1)

    mu0 = centres[np.argmax(counts)]
    a0 = counts.max()
    sigma0 = max(0.4, float(np.std(abs_g_in_bin)) * 0.5)
    try:
        popt, _ = curve_fit(
            _gaussian,
            centres[nz],
            counts[nz],
            p0=(a0, mu0, sigma0),
            maxfev=5000,
            bounds=([0, mu0 - 5, 0.05], [np.inf, mu0 + 5, 5.0]),
        )
        _, mu, sigma = popt
        sigma = abs(float(sigma))
        return float(mu), sigma
    except Exception:
        med = float(np.nanmedian(abs_g_in_bin))
        mad = float(np.nanmedian(np.abs(abs_g_in_bin - med))) * 1.4826
        return med, max(mad, 0.1)


def findbin(mag: np.ndarray, around: tuple[int, int]) -> tuple[float, float]:
    """Paper's NumberCount.ipynb cell 4 ``findbin``.

    Histogram M_G with 101 bins, find the peak, fit a Gaussian on a window of
    ``[argmax-around[0]: argmax+around[1]]`` indices around the peak with the
    paper's literal initial guess ``p0=[350000., x[argmax], 1.]``, and return
    ``(round(mu - 2σ, 2), round(mu + 2σ, 2))`` as the (M_bright, M_faint) cuts.

    `around` is hand-picked per bin index in paper cell 4 — see ``paper_findbin_window``.
    """
    if mag.size < 50:
        raise ValueError(f"findbin: not enough stars to fit ({mag.size} < 50)")
    y, edges = np.histogram(mag, bins=101)
    if y.max() == 0:
        raise ValueError("findbin: empty histogram")
    x = 0.5 * (edges[:-1] + edges[1:])
    peak = int(np.argmax(y))
    lo = max(peak - around[0], 0)
    hi = min(peak + around[1], len(x))
    xfit = x[lo:hi]
    yfit = y[lo:hi]
    # Paper's NumberCount.ipynb cell 4 hard-codes the amplitude seed:
    #   p0=[350000., x[argmax(y)], 1.]
    # This is critical for bin index 11 (BP-RP=1.8): seeding with
    # ``y.max()`` instead of 350000 lands curve_fit on a near-delta minimum
    # and produces a degenerate window. Using the paper's literal p0 fixes
    # bin 11 (cuts 7.54..8.48 instead of 7.48..8.54).
    p0 = (350000.0, float(x[peak]), 1.0)
    popt, _ = curve_fit(_gaussian, xfit, yfit, p0=p0, maxfev=5000)
    _, mu, sigma = popt
    sigma = abs(float(sigma))
    m_bright = round(float(mu) - 2.0 * sigma, 2)
    m_faint = round(float(mu) + 2.0 * sigma, 2)
    return m_bright, m_faint


def paper_findbin_window(i: int) -> tuple[int, int]:
    """Paper's hand-picked ``around`` window per colour-bin index (NumberCount.ipynb cell 4)."""
    if i < 13:
        return (5, 7)
    if i <= 16:
        return (17, 17)
    return (31, 31)


def build_colour_bins(
    df: pd.DataFrame,
    colour_bin_step: str,
    magnitude_window_per_colour: str,
    cmd_df: pd.DataFrame | None = None,
) -> List[ColourBin]:
    """Return per-colour-bin (M_bright, M_faint) windows.

    Paper-faithful path (when ``cmd_df`` is provided): use paper's ``findbin`` on the
    separate CMD-source sample (NumberCount.ipynb cell 4) — 101-bin histogram, asymmetric
    peak window per bin index, ±2σ rounded to 2 decimal places.

    Legacy fallback (``cmd_df is None``): fit the loose Gaussian on the number-count
    sample's M_G distribution directly.

    `df` is always the number-count sample, used for ``n_in_bin`` counts and as a fallback
    M_G source if the CMD sample is missing.
    """
    edges = colour_bin_edges(colour_bin_step)
    k = MAGNITUDE_WINDOW_SIGMA[magnitude_window_per_colour]
    bp_rp = df["bp_rp"].values
    abs_g = df["abs_g_mag"].values

    if cmd_df is not None:
        cmd_bp_rp = cmd_df["bp_rp"].values
        cmd_mg = cmd_df["mg"].values

    bins: List[ColourBin] = []
    for i in range(len(edges) - 1):
        br_min = float(edges[i])
        br_max = float(edges[i + 1])
        sel = (bp_rp >= br_min) & (bp_rp < br_max) & np.isfinite(abs_g)

        if cmd_df is not None:
            cmd_sel = (cmd_bp_rp > br_min) & (cmd_bp_rp < br_max) & np.isfinite(cmd_mg)
            mag_for_fit = cmd_mg[cmd_sel]
            try:
                m_bright, m_faint = findbin(mag_for_fit, paper_findbin_window(i))
                mu = 0.5 * (m_bright + m_faint)
                sigma = (m_faint - m_bright) / (2.0 * 2.0)  # paper's findbin uses ±2σ
            except Exception:
                # Fall back to the loose fit on the number-count sample for this bin.
                mu, sigma = fit_main_sequence_gaussian(abs_g[sel])
                m_bright = mu - k * sigma
                m_faint = mu + k * sigma
        else:
            mu, sigma = fit_main_sequence_gaussian(abs_g[sel])
            m_bright = mu - k * sigma
            m_faint = mu + k * sigma

        # Paper ADQL one-decimal selection cuts (rounded from the two-decimal `findbin`
        # output). See NumberCount.ipynb cell 7 — the query string formatted M_G with
        # ``{2:.1f}`` and ``{3:.1f}``.
        m_bright_query = round(float(m_bright), 1)
        m_faint_query = round(float(m_faint), 1)
        bins.append(
            ColourBin(
                index=i,
                br_min=br_min,
                br_max=br_max,
                mu=float(mu),
                sigma=float(sigma),
                m_bright=float(m_bright),
                m_faint=float(m_faint),
                n_in_bin=int(sel.sum()),
                m_bright_query=m_bright_query,
                m_faint_query=m_faint_query,
                selection_rounding_mode="paper_one_decimal",
                bprp_interval_policy="inclusive_between",
            )
        )
    return bins


def select_within_window(df: pd.DataFrame, cb: ColourBin) -> pd.DataFrame:
    """Apply the same selection the Gaia ADQL query did.

    Paper ADQL semantics (NumberCount.ipynb cell 7):
    - ``bp_rp BETWEEN {br_min:.2f} AND {br_max:.2f}`` — inclusive on both ends.
    - ``-5*log10(1000/parallax)+5+G BETWEEN {m_bright:.1f} AND {m_faint:.1f}`` —
      magnitude cuts use ONE decimal (the query format strings strip the second).

    To match the paper we use ``m_bright_query`` / ``m_faint_query`` (one-decimal
    rounded) for the selection, while ``m_bright`` / ``m_faint`` (two-decimal
    `findbin`) are still used for ``calc_lim``.
    """
    bp_rp = df["bp_rp"].values
    abs_g = df["abs_g_mag"].values
    if cb.bprp_interval_policy == "inclusive_between":
        bp_sel = (bp_rp >= cb.br_min) & (bp_rp <= cb.br_max)
    else:
        bp_sel = (bp_rp >= cb.br_min) & (bp_rp < cb.br_max)
    if cb.selection_rounding_mode == "paper_one_decimal":
        m_bright = cb.m_bright_query
        m_faint = cb.m_faint_query
    else:
        m_bright = cb.m_bright
        m_faint = cb.m_faint
    sel = bp_sel & (abs_g >= m_bright) & (abs_g <= m_faint)
    return df.loc[sel].reset_index(drop=True)


def colour_bins_to_frame(bins: List[ColourBin]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "index": b.index,
                "br_min": b.br_min,
                "br_max": b.br_max,
                "mu": b.mu,
                "sigma": b.sigma,
                "m_bright": b.m_bright,
                "m_faint": b.m_faint,
                "m_bright_fit": b.m_bright_fit,
                "m_faint_fit": b.m_faint_fit,
                "m_bright_query": b.m_bright_query,
                "m_faint_query": b.m_faint_query,
                "selection_rounding_mode": b.selection_rounding_mode,
                "bprp_interval_policy": b.bprp_interval_policy,
                "n_in_bin": b.n_in_bin,
            }
            for b in bins
        ]
    )


def colour_bins_from_frame(df: pd.DataFrame) -> List[ColourBin]:
    out: List[ColourBin] = []
    for _, row in df.iterrows():
        m_bright = float(row["m_bright"])
        m_faint = float(row["m_faint"])
        m_bright_query = float(row.get("m_bright_query", round(m_bright, 1)))
        m_faint_query = float(row.get("m_faint_query", round(m_faint, 1)))
        out.append(
            ColourBin(
                index=int(row["index"]),
                br_min=float(row["br_min"]),
                br_max=float(row["br_max"]),
                mu=float(row["mu"]),
                sigma=float(row["sigma"]),
                m_bright=m_bright,
                m_faint=m_faint,
                n_in_bin=int(row["n_in_bin"]),
                m_bright_query=m_bright_query,
                m_faint_query=m_faint_query,
                selection_rounding_mode=str(
                    row.get("selection_rounding_mode", "paper_one_decimal")
                ),
                bprp_interval_policy=str(
                    row.get("bprp_interval_policy", "inclusive_between")
                ),
            )
        )
    return out
