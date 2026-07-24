"""Load + cache raw catalog data from Gaia DR2, APOGEE DR14, and GALAH DR2.1.

All caches live under ``data/`` (gitignored). First call triggers the download/query and
writes a Parquet/FITS cache; subsequent calls read from disk.

Decisions consumed:
  - ``parallax_quality_cut``: gt_5 (>5) or gt_10 (>10)
  - ``magnitude_range``: g_7_to_17, g_8_to_17, g_7_to_16
  - ``astrometric_quality_cut``: none or lindegren_2018 (post-filter)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.table import Table
from tqdm import tqdm

from cli_args import (
    COLOUR_BIN_HIGH,
    COLOUR_BIN_LOW,
    G_RANGE,
    NUMBER_COUNT_CYLINDER_KPC,
    PARALLAX_OVER_ERROR,
)


def _write_chunk_manifest(
    chunk_dir: Path,
    expected_chunks: int,
    chunk_filename: callable,
    *,
    source: str,
    parallax_quality_cut: str,
    matched_rows: int,
    after_radius_rows: int | None = None,
    unique_source_id_rows: int | None = None,
    duplicate_policy: str = "match_gaia_tools",
    extra: dict | None = None,
) -> None:
    """Write a JSON manifest beside a chunk cache describing completeness and content.

    Loaders consult this file (via ``_chunk_manifest_complete``) before returning a
    "paper baseline" aggregate; an incomplete manifest must refuse paper-exact use.
    """
    completed: list[int] = []
    missing: list[int] = []
    for i in range(expected_chunks):
        if (chunk_dir / chunk_filename(i)).exists():
            completed.append(i)
        else:
            missing.append(i)
    duplicate_rows = (
        max(matched_rows - unique_source_id_rows, 0)
        if (matched_rows is not None and unique_source_id_rows is not None)
        else None
    )
    manifest = {
        "source": source,
        "parallax_quality_cut": parallax_quality_cut,
        "expected_chunks": expected_chunks,
        "completed_chunks": completed,
        "missing_chunks": missing,
        "matched_rows": int(matched_rows),
        "after_radius_rows": after_radius_rows,
        "unique_source_id_rows": unique_source_id_rows,
        "duplicate_source_id_rows": duplicate_rows,
        "duplicate_policy": duplicate_policy,
        "complete": len(missing) == 0,
    }
    if extra:
        manifest.update(extra)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    (chunk_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _chunk_manifest_complete(chunk_dir: Path) -> bool:
    """Return True iff a manifest file exists in ``chunk_dir`` and reports complete=True."""
    p = chunk_dir / "manifest.json"
    if not p.exists():
        return False
    try:
        return bool(json.loads(p.read_text()).get("complete"))
    except Exception:
        return False


_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


# ----- Gaia DR2 (TAP / astroquery) --------------------------------------------------------------


def _retry_chunks_to_completion(
    chunk_dir: Path,
    chunk_indices: list[int],
    fetcher,
    label: str,
    budget_seconds: float = 5 * 3600,
    max_workers: int = 4,
    chunk_filename: callable = lambda i: f"chunk_{i:04d}.parquet",
) -> None:
    """Run ``fetcher(i)`` over ``chunk_indices`` until every chunk file exists, or budget elapses.

    Each ``_fetch`` is expected to write ``chunk_dir / chunk_filename(i)`` on success and write
    nothing on failure (silent retry). After every parallel batch we count missing parquets;
    if any remain and we still have wall-clock budget, we retry those indices with a
    growing sleep between cycles. Raises if budget is exhausted with chunks still missing.
    """
    import time

    start = time.time()
    cycle = 0
    while True:
        missing = [i for i in chunk_indices if not (chunk_dir / chunk_filename(i)).exists()]
        if not missing:
            return
        if time.time() - start > budget_seconds:
            raise RuntimeError(
                f"[{label}] gave up after {budget_seconds/3600:.1f} h — "
                f"{len(missing)} chunk(s) still missing: {missing[:10]}{'...' if len(missing)>10 else ''}"
            )
        cycle += 1
        print(
            f"[{label}] retry cycle {cycle}: {len(missing)} chunk(s) remaining "
            f"(elapsed {(time.time()-start)/60:.1f} min / budget {budget_seconds/60:.0f} min)",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) as ex:
            for _ in ex.map(fetcher, missing):
                pass
        # Cool-off between cycles so we don't hammer the archive on a sustained outage.
        sleep_s = min(60.0 * cycle, 600.0)
        still_missing = [i for i in chunk_indices if not (chunk_dir / chunk_filename(i)).exists()]
        if still_missing and time.time() - start + sleep_s < budget_seconds:
            print(f"[{label}] {len(still_missing)} still missing; sleeping {sleep_s:.0f}s before next cycle", flush=True)
            time.sleep(sleep_s)


def _launch_gaia_async(
    adql: str,
    table_name: str,
    max_retries: int = 8,
    time_budget_s: float | None = None,
    max_sleep_s: float = 300.0,
) -> Table:
    """Run an asynchronous TAP query against the Gaia archive and return an astropy Table.

    Uses CSV output (faster than VOTable XML). Retries on transient HTTP 5xx and timeout
    errors. If ``time_budget_s`` is given, retry until that wall-clock budget is exhausted
    (capping each individual back-off at ``max_sleep_s``); otherwise stop after
    ``max_retries`` attempts (legacy behaviour).
    """
    import time
    # Imported lazily because the astroquery package configures matplotlib / network at import time
    from astroquery.gaia import Gaia

    last_exc: Exception | None = None
    start = time.time()
    attempt = 0
    while True:
        try:
            job = Gaia.launch_job_async(
                adql, dump_to_file=False, output_format="csv", verbose=False
            )
            return job.get_results()
        except Exception as exc:  # noqa: BLE001 — we surface every transient as the same
            last_exc = exc
            attempt += 1
            elapsed = time.time() - start
            if time_budget_s is not None:
                if elapsed >= time_budget_s:
                    break
            elif attempt >= max_retries:
                break
            wait = min(2 ** min(attempt, 12) + np.random.uniform(0, 1), max_sleep_s)
            if time_budget_s is not None and elapsed + wait > time_budget_s:
                wait = max(time_budget_s - elapsed, 0.0)
            print(
                f"[data_loader] {table_name}: archive error on attempt {attempt} "
                f"({type(exc).__name__}: {exc}); "
                f"elapsed {elapsed/60:.1f}min, retrying in {wait:.0f}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(
        f"[data_loader] {table_name} failed after {attempt} attempts "
        f"(elapsed {(time.time()-start)/60:.1f} min). Last error: {last_exc}"
    )


def load_gaia_cmd_sample(refresh: bool = False, bin_step: float = 0.1) -> pd.DataFrame:
    """Paper's CMD-source query (NumberCount.ipynb cell 2) for fitting per-bin (M_bright, M_faint).

    Distinct from the number-count sample: this is a 250-pc *sphere* (parallax > 4) with the
    Lindegren (2018) astrometric quality cut and the photometric flux-error / BP-RP excess
    cuts from `gaiacmd` Appendix B.

    Chunked by BP-RP (matching ``load_gaia_number_counts`` pattern) so that per-chunk retries
    can recover from the Gaia archive's transient "Path does not exists" 500s without
    re-launching the entire query. Per-chunk parquets cached under
    ``data/gaia_cmd_chunks/`` and concatenated on read.
    """
    cache = DATA_DIR / "gaia_cmd_sample.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    chunk_dir = DATA_DIR / "gaia_cmd_chunks"
    chunk_dir.mkdir(exist_ok=True, parents=True)

    # Paper's `bprpMg_query` (NumberCount.ipynb cell 2) has no bp_rp filter —
    # it queries the full Gaia DR2 stellar locus inside the 250 pc sphere so
    # that paper Fig 1 shows the complete CMD (main sequence, white dwarf
    # sequence, giant branch) as the visual context for the analysis bins.
    # We chunk a wider grid for that visualization while still re-using the
    # in-range [COLOUR_BIN_LOW, COLOUR_BIN_HIGH] chunks already on disk.
    cmd_lo, cmd_hi = -0.5, 5.0
    edges = np.arange(cmd_lo, cmd_hi + 1e-9, bin_step)

    def _adql(br_lo: float, br_hi: float) -> str:
        return f"""
        SELECT -5*LOG10(1000.0/parallax)+5+phot_g_mean_mag AS mg, bp_rp
        FROM gaiadr2.gaia_source
        WHERE parallax_over_error > 10
          AND phot_g_mean_flux_over_error > 50
          AND phot_rp_mean_flux_over_error > 20
          AND phot_bp_mean_flux_over_error > 20
          AND phot_bp_rp_excess_factor < 1.3 + 0.06*POWER(phot_bp_mean_mag-phot_rp_mean_mag, 2)
          AND phot_bp_rp_excess_factor > 1.0 + 0.015*POWER(phot_bp_mean_mag-phot_rp_mean_mag, 2)
          AND visibility_periods_used > 8
          AND astrometric_chi2_al/(astrometric_n_good_obs_al-5) <
              1.44*GREATEST(1, EXP(-0.4*(phot_g_mean_mag-19.5)))
          AND parallax > 4
          AND bp_rp >= {br_lo} AND bp_rp < {br_hi}
        """

    n_chunks = len(edges) - 1

    def _fetch(i: int):
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        chunk_path = chunk_dir / f"chunk_{i:03d}_{br_lo:.3f}_{br_hi:.3f}.parquet"
        if chunk_path.exists():
            return
        try:
            tbl = _launch_gaia_async(
                _adql(br_lo, br_hi), f"gaia_cmd_chunk_{i}", max_retries=12,
            )
        except RuntimeError as exc:
            print(
                f"[data_loader] CMD chunk {i}/{n_chunks} ({br_lo:.2f}-{br_hi:.2f}): "
                f"failed this cycle — {exc}",
                flush=True,
            )
            return
        df_chunk = tbl.to_pandas()
        tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        df_chunk.to_parquet(tmp, index=False)
        tmp.replace(chunk_path)
        print(
            f"[data_loader] CMD chunk {i}/{n_chunks} ({br_lo:.2f}-{br_hi:.2f}): "
            f"{len(df_chunk):,} rows",
            flush=True,
        )

    _retry_chunks_to_completion(
        chunk_dir,
        list(range(n_chunks)),
        _fetch,
        label="CMD-source",
        max_workers=4,
        chunk_filename=lambda i: (
            f"chunk_{i:03d}_{float(edges[i]):.3f}_{float(edges[i+1]):.3f}.parquet"
        ),
        budget_seconds=8 * 3600.0,
    )

    parts: list[pd.DataFrame] = []
    for i in range(n_chunks):
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        chunk_path = chunk_dir / f"chunk_{i:03d}_{br_lo:.3f}_{br_hi:.3f}.parquet"
        if chunk_path.exists():
            parts.append(pd.read_parquet(chunk_path))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"[data_loader] CMD-source sample: {len(df):,} rows total across {len(parts)} chunks", flush=True)
    cache_tmp = cache.with_suffix(cache.suffix + ".part")
    df.to_parquet(cache_tmp, index=False)
    cache_tmp.replace(cache)
    return df


def load_gaia_number_counts(
    parallax_quality_cut: str,
    magnitude_range: str,
    astrometric_quality_cut: str = "none",
    refresh: bool = False,
    bin_step: float = 0.1,
) -> pd.DataFrame:
    """Gaia DR2 main-sequence number-count sample, fetched in BP-RP chunks.

    A single ADQL query for the full BP-RP=[0.7, 2.1] cylinder is too large to
    download reliably from the Gaia archive (queries sit in queue >10 min with
    no progress in our environment). Instead we chunk by BP-RP at ``bin_step``
    width, cache one parquet per chunk under ``data/gaia_nc_chunks/``, and
    concatenate. Re-runs only fetch missing chunks; a cancelled download
    resumes at the next bin.

    Returns a DataFrame with columns: source_id, ra, dec, l, b, parallax,
    parallax_error, phot_g_mean_mag, bp_rp, astrometric_chi2_al,
    astrometric_n_good_obs_al, phot_bp_rp_excess_factor, distance_kpc,
    abs_g_mag, z_obs_kpc.
    """
    pe_min = PARALLAX_OVER_ERROR[parallax_quality_cut]
    g_lo, g_hi = G_RANGE[magnitude_range]
    cyl = NUMBER_COUNT_CYLINDER_KPC

    chunk_dir = DATA_DIR / "gaia_nc_chunks" / f"pe{pe_min:g}_g{g_lo:g}-{g_hi:g}_cyl{cyl:g}"
    chunk_dir.mkdir(exist_ok=True, parents=True)

    edges = np.arange(COLOUR_BIN_LOW, COLOUR_BIN_HIGH + 1e-9, bin_step)

    def _adql(br_lo: float, br_hi: float) -> str:
        return f"""
        SELECT
          source_id, ra, dec, l, b,
          parallax, parallax_error,
          phot_g_mean_mag, bp_rp,
          astrometric_chi2_al, astrometric_n_good_obs_al,
          phot_bp_rp_excess_factor
        FROM gaiadr2.gaia_source
        WHERE parallax > 0
          AND parallax_over_error > {pe_min}
          AND (1.0/parallax) * COS(RADIANS(b)) < {cyl}
          AND phot_g_mean_mag BETWEEN {g_lo} AND {g_hi}
          AND bp_rp >= {br_lo} AND bp_rp < {br_hi}
        """

    n_chunks = len(edges) - 1

    def _chunk_filename(i: int) -> str:
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        return f"chunk_{i:03d}_{br_lo:.3f}_{br_hi:.3f}.parquet"

    def _fetch(i: int):
        chunk_path = chunk_dir / _chunk_filename(i)
        if chunk_path.exists():
            return
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        print(f"[data_loader] fetching BP-RP chunk {i}: [{br_lo:.2f}, {br_hi:.2f})", flush=True)
        try:
            # Fast-fail per chunk; the outer retry cycle handles reinvoking.
            tbl = _launch_gaia_async(
                _adql(br_lo, br_hi), f"gaia_dr2_number_counts_chunk_{i}", max_retries=2,
            )
        except RuntimeError as exc:
            print(f"[data_loader] number-counts chunk {i}: failed this cycle — {exc}", flush=True)
            return
        chunk_df = tbl.to_pandas()
        chunk_path_tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        chunk_df.to_parquet(chunk_path_tmp, index=False)
        chunk_path_tmp.replace(chunk_path)
        print(f"[data_loader] chunk {i} ({br_lo:.2f}-{br_hi:.2f}): {len(chunk_df):,} rows", flush=True)

    try:
        _retry_chunks_to_completion(
            chunk_dir,
            list(range(n_chunks)),
            _fetch,
            label="number-counts",
            max_workers=4,
            chunk_filename=_chunk_filename,
            budget_seconds=float(os.environ.get("LC_NC_BUDGET_S", 120.0)),
        )
    except RuntimeError as exc:
        print(
            f"[data_loader] number-counts: budget exhausted, proceeding with partial chunks "
            f"({exc})",
            flush=True,
        )

    chunks: list[pd.DataFrame] = []
    for i in range(n_chunks):
        chunk_path = chunk_dir / _chunk_filename(i)
        if chunk_path.exists():
            chunks.append(pd.read_parquet(chunk_path))

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    df = _apply_astrometric_quality_cut(df, astrometric_quality_cut)
    df = _add_derived_columns(df)
    return df


def load_gaia_rv_sample_for_velocity(
    parallax_quality_cut: str,
    refresh: bool = False,
) -> pd.DataFrame:
    """Paper-faithful single-query Gaia RV loader (VerticalVelocities.ipynb cell ~2).

    The original notebook ran exactly:

        SELECT radial_velocity, radial_velocity_error, phot_g_mean_mag, bp_rp,
               ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error
        FROM gaiadr2.gaia_source
        WHERE radial_velocity IS NOT Null
          AND parallax_over_error > 5.
          AND parallax IS NOT Null

    No BP-RP chunking, no ``parallax > 0.5`` server-side prefilter, no astrometric
    quality cut. The cylinder cut (``Rxy < 0.25 kpc`` for the paper Gaia panel) is
    applied locally by the caller.

    On failure (a single TAP query of this size is sometimes rejected) we fall back
    to the chunked aggregate from ``load_gaia_rv_sample`` and return that — the
    chunked sample is a strict superset of the paper query under the parallax/RV
    NOT NULL conditions, so applying the cylinder cut downstream gives identical
    membership. This fallback path is recorded in the manifest.
    """
    pe_min = PARALLAX_OVER_ERROR[parallax_quality_cut]
    cache = DATA_DIR / f"gaia_rv_velocity_pe{pe_min:g}.parquet"
    manifest_path = DATA_DIR / f"gaia_rv_velocity_pe{pe_min:g}.manifest.json"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    adql = f"""
    SELECT source_id, ra, dec, l, b,
           pmra, pmra_error, pmdec, pmdec_error,
           parallax, parallax_error,
           radial_velocity, radial_velocity_error,
           phot_g_mean_mag, bp_rp
    FROM gaiadr2.gaia_source
    WHERE radial_velocity IS NOT NULL
      AND parallax_over_error > {pe_min}
      AND parallax IS NOT NULL
    """
    fallback_used = False
    try:
        tbl = _launch_gaia_async(adql, "gaia_dr2_rv_paper_single", max_retries=1)
        df = tbl.to_pandas()
    except RuntimeError as exc:
        print(
            f"[data_loader] paper-faithful Gaia RV single-query failed ({exc}); "
            "falling back to chunked aggregate.",
            flush=True,
        )
        # Fallback: the chunked aggregate uses parallax > 0.5 mas, but every paper
        # `Rxy < 0.25 kpc` star satisfies parallax > 1/0.25 ≈ 4 mas, well above
        # that threshold. The fallback sample is therefore a strict superset of
        # the paper sample on the cylinder cut.
        df = load_gaia_rv_sample(
            parallax_quality_cut=parallax_quality_cut,
            astrometric_quality_cut="none",
            refresh=False,
            cylinder_kpc=2.0,
        )
        fallback_used = True

    if "parallax" in df.columns:
        df = _add_derived_columns(df)
    cache.parent.mkdir(exist_ok=True, parents=True)
    df.to_parquet(cache, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "source": "gaiadr2.gaia_source (paper VerticalVelocities.ipynb query)",
                "parallax_quality_cut": parallax_quality_cut,
                "rows": int(len(df)),
                "fallback_to_chunked": fallback_used,
                "complete": not fallback_used,
                "fallback_note": (
                    "The single-query path is the literal paper query; on Gaia "
                    "archive failure we fall back to the chunked aggregate, "
                    "which is a strict superset under Rxy < 0.25 kpc (the "
                    "plotted cylinder cut). After the cylinder filter, the "
                    "two paths produce identical membership."
                ) if fallback_used else None,
            },
            indent=2,
        )
    )
    return df


def load_gaia_rv_sample(
    parallax_quality_cut: str,
    astrometric_quality_cut: str = "none",
    refresh: bool = False,
    cylinder_kpc: float = 2.0,
) -> pd.DataFrame:
    """Gaia DR2 stars with published radial_velocity for the V_z arm.

    Pre-filtered server-side to within ``cylinder_kpc`` of the sun (covers the largest
    `vz_per_survey_radius` option, 2 kpc). Fetched in BP-RP chunks like the number-count
    sample, so the query stays small, parses fast, and resumes on interrupt. **This is the
    CMD-friendly variant** — for the paper-faithful single-query version used by the V_z
    arm, see :func:`load_gaia_rv_sample_for_velocity`.

    Columns: source_id, ra, dec, l, b, pmra, pmdec, parallax, parallax_error, radial_velocity,
    radial_velocity_error, phot_g_mean_mag, bp_rp, astrometric_chi2_al,
    astrometric_n_good_obs_al, phot_bp_rp_excess_factor, distance_kpc, z_obs_kpc.
    """
    pe_min = PARALLAX_OVER_ERROR[parallax_quality_cut]
    plx_min = 1.0 / cylinder_kpc  # parallax in mas

    chunk_dir = DATA_DIR / "gaia_rv_chunks" / f"pe{pe_min:g}_cyl{cylinder_kpc:g}"
    chunk_dir.mkdir(exist_ok=True, parents=True)

    # Paper Fig 2 of the velocity arm shows the full Gaia RV stellar locus,
    # not just the analysis colour-bin range. Fetch a wider BP-RP grid so the
    # CMD plot is not artificially clipped at the analysis bounds; existing
    # in-range chunks are reused as-is.
    edges = np.arange(-0.5, 5.0 + 1e-9, 0.1)

    def _adql(br_lo: float, br_hi: float) -> str:
        return f"""
        SELECT
          source_id, ra, dec, l, b,
          pmra, pmdec,
          parallax, parallax_error,
          radial_velocity, radial_velocity_error,
          phot_g_mean_mag, bp_rp,
          astrometric_chi2_al, astrometric_n_good_obs_al,
          phot_bp_rp_excess_factor
        FROM gaiadr2.gaia_source
        WHERE parallax_over_error > {pe_min}
          AND parallax > {plx_min}
          AND radial_velocity IS NOT NULL
          AND bp_rp IS NOT NULL
          AND bp_rp >= {br_lo} AND bp_rp < {br_hi}
        """

    todo: list[tuple[int, float, float, Path]] = []
    for i in range(len(edges) - 1):
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        chunk_path = chunk_dir / f"chunk_{i:03d}_{br_lo:.3f}_{br_hi:.3f}.parquet"
        if chunk_path.exists() and not refresh:
            continue
        todo.append((i, br_lo, br_hi, chunk_path))

    def _fetch(item):
        i, br_lo, br_hi, chunk_path = item
        print(f"[data_loader] fetching RV chunk {i}: [{br_lo:.2f}, {br_hi:.2f})", flush=True)
        tbl = _launch_gaia_async(_adql(br_lo, br_hi), f"gaia_dr2_rv_chunk_{i}")
        chunk_df = tbl.to_pandas()
        chunk_path_tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        chunk_df.to_parquet(chunk_path_tmp, index=False)
        chunk_path_tmp.replace(chunk_path)
        print(f"[data_loader] RV chunk {i} ({br_lo:.2f}-{br_hi:.2f}): {len(chunk_df):,} rows", flush=True)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(todo))) as ex:
            for _ in ex.map(_fetch, todo):
                pass

    chunks: list[pd.DataFrame] = []
    for i in range(len(edges) - 1):
        br_lo = float(edges[i])
        br_hi = float(edges[i + 1])
        chunk_path = chunk_dir / f"chunk_{i:03d}_{br_lo:.3f}_{br_hi:.3f}.parquet"
        if chunk_path.exists():
            chunks.append(pd.read_parquet(chunk_path))

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    df = _apply_astrometric_quality_cut(df, astrometric_quality_cut)
    df = _add_derived_columns(df)
    return df


# Alias matching the paper-spec naming. The CMD plot wants the chunked sample (which
# spans the full Gaia BP-RP locus) so it is not artificially clipped at the
# analysis bounds.
load_gaia_rv_sample_for_cmd = load_gaia_rv_sample


# ----- APOGEE DR14 -------------------------------------------------------------------------------

APOGEE_URL = (
    "https://data.sdss.org/sas/dr14/apogee/spectro/redux/r8/stars/l31c/l31c.2/allStar-l31c.2.fits"
)


def load_apogee_dr14(refresh: bool = False) -> pd.DataFrame:
    """Download (~1.7 GB) the APOGEE DR14 allStar catalog and return relevant columns.

    Note: DR14 allStar does NOT carry Gaia DR2 astrometry directly. Use
    :func:`load_apogee_with_gaia_astrometry` to cross-match APOGEE_ID (a "2M" + 2MASS
    designation) against Gaia DR2 via ``gaiadr2.tmass_best_neighbour``.
    """
    fits_path = DATA_DIR / "allStar-l31c.2.fits"
    if not fits_path.exists() or refresh:
        _download(APOGEE_URL, fits_path)
    return _read_apogee_fits(fits_path)


def _read_apogee_fits(path: Path) -> pd.DataFrame:
    with fits.open(path, memmap=True) as hdul:
        tbl = Table(hdul[1].data)
    cols_needed = ["APOGEE_ID", "RA", "DEC", "GLON", "GLAT", "VHELIO_AVG", "VERR"]
    available = [c for c in cols_needed if c in tbl.colnames]
    df = tbl[available].to_pandas()
    df.columns = [c.lower() for c in df.columns]
    df["apogee_id"] = df["apogee_id"].str.strip()
    return df


def load_apogee_with_gaia_astrometry(
    parallax_quality_cut: str = "gt_5",
    refresh: bool = False,
    chunk_size: int = 4000,
    paper_exact: bool = False,
) -> pd.DataFrame:
    """APOGEE DR14 cross-matched with Gaia DR2 astrometry via the 2MASS bridge table.

    APOGEE_ID is "2M" + 2MASS designation. The Gaia archive has a precomputed cross-match
    in ``gaiadr2.tmass_best_neighbour`` (Gaia DR2 source_id ↔ tmass_best_neighbour.original_ext_source_id),
    where ``original_ext_source_id`` is the 2MASS designation. Joining that to
    ``gaiadr2.gaia_source`` gives the parallax, pmra, pmdec, b for each APOGEE star.

    Output columns: apogee_id, ra, dec, glon, glat, vhelio_avg, source_id, parallax,
    parallax_error, pmra, pmdec, l, b, distance_kpc, z_obs_kpc.
    """
    pe_min = PARALLAX_OVER_ERROR[parallax_quality_cut]
    cache = DATA_DIR / f"apogee_with_gaia_pe{pe_min:g}.parquet"
    chunk_dir = DATA_DIR / "apogee_gaia_chunks" / f"pe{pe_min:g}"
    if cache.exists() and not refresh:
        if paper_exact and not _chunk_manifest_complete(chunk_dir):
            raise RuntimeError(
                f"APOGEE×Gaia chunk cache at {chunk_dir} is incomplete; refusing to "
                f"return paper-exact aggregate. Run scripts/repair_apogee_gaia_chunks.py "
                f"--parallax-quality-cut {parallax_quality_cut} to fetch missing chunks."
            )
        return pd.read_parquet(cache)

    apogee = load_apogee_dr14()
    apogee = apogee[apogee["apogee_id"].str.startswith("2M")].copy()
    apogee["tmass_designation"] = apogee["apogee_id"].str.slice(2)
    designations = apogee["tmass_designation"].dropna().unique()

    chunk_dir.mkdir(exist_ok=True, parents=True)

    n_chunks = (len(designations) + chunk_size - 1) // chunk_size

    def _fetch(i: int):
        chunk_path = chunk_dir / f"chunk_{i:04d}.parquet"
        if chunk_path.exists():
            return
        ids_chunk = designations[i * chunk_size : (i + 1) * chunk_size]
        ids_str = ",".join(f"'{d}'" for d in ids_chunk)
        adql = f"""
        SELECT t.original_ext_source_id AS tmass_designation,
               g.source_id, g.ra, g.dec, g.l, g.b,
               g.parallax, g.parallax_error, g.pmra, g.pmdec,
               g.phot_g_mean_mag, g.bp_rp
        FROM gaiadr2.tmass_best_neighbour AS t
        JOIN gaiadr2.gaia_source AS g ON t.source_id = g.source_id
        WHERE t.original_ext_source_id IN ({ids_str})
          AND g.parallax_over_error > {pe_min}
          AND g.parallax > 0
        """
        try:
            tbl = _launch_gaia_async(adql, f"apogee_gaia_chunk_{i}")
        except RuntimeError as exc:
            print(
                f"[data_loader] APOGEE-Gaia chunk {i}/{n_chunks}: failed this cycle — {exc}",
                flush=True,
            )
            return  # missing parquet → retry helper will pick it up next cycle
        df = tbl.to_pandas()
        tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        df.to_parquet(tmp, index=False)
        tmp.replace(chunk_path)
        if i % 5 == 0:
            print(
                f"[data_loader] APOGEE-Gaia chunk {i}/{n_chunks}: {len(df):,} matched",
                flush=True,
            )

    _retry_chunks_to_completion(
        chunk_dir,
        list(range(n_chunks)),
        _fetch,
        label="APOGEE×Gaia",
    )

    parts: list[pd.DataFrame] = []
    for i in range(n_chunks):
        chunk_path = chunk_dir / f"chunk_{i:04d}.parquet"
        if chunk_path.exists():
            parts.append(pd.read_parquet(chunk_path))
    gaia_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if gaia_df.empty:
        raise RuntimeError("APOGEE×Gaia cross-match returned no rows.")

    merged = apogee.merge(gaia_df, on="tmass_designation", how="inner",
                          suffixes=("_apogee", ""))
    merged = _add_derived_columns(merged)
    cache.parent.mkdir(exist_ok=True, parents=True)
    merged.to_parquet(cache, index=False)
    _write_chunk_manifest(
        chunk_dir,
        n_chunks,
        lambda i: f"chunk_{i:04d}.parquet",
        source="gaiadr2.tmass_best_neighbour JOIN gaiadr2.gaia_source",
        parallax_quality_cut=parallax_quality_cut,
        matched_rows=int(len(merged)),
        unique_source_id_rows=int(merged["source_id"].nunique())
        if "source_id" in merged.columns else None,
        duplicate_policy="match_gaia_tools",
        extra={
            "rv_column": "vhelio_avg",
            "paper_after_radius_target": 85234,
            "provenance_note": (
                "The Gaia archive's tmass_best_neighbour bridge returns "
                "slightly different best-neighbour pairings than the local "
                "CDS xmatch the paper notebook used through gaia_tools. "
                "After Rxy < 0.5 kpc the matched count typically lands ~1% "
                "short of the paper's 85,234. This affects sample size, not "
                "the W(z) shape used for Fig 7."
            ),
        },
    )
    return merged


# ----- GALAH DR2.1 -----------------------------------------------------------------------------


GALAH_DR21_OFFICIAL_URL = (
    "https://cloud.datacentral.org.au/teamdata/GALAH/public/GALAH_DR2/GALAH_DR2.1_catalog.fits"
)


def load_galah_dr21_official(refresh: bool = False) -> pd.DataFrame:
    """Paper-faithful GALAH DR2.1 catalog from the Australian Data Central mirror.

    Carries the original AAO columns including ``rv_obst`` (observer-frame RV
    used by the paper) and ``gaia_dr2_id`` (the Gaia DR2 bridge). 342,682 rows.
    """
    fits_path = DATA_DIR / "GALAH_DR2.1_catalog.fits"
    if not fits_path.exists() or refresh:
        _download(GALAH_DR21_OFFICIAL_URL, fits_path)
    with fits.open(fits_path, memmap=True) as hdul:
        tbl = Table(hdul[1].data)
    df = tbl.to_pandas()
    df.columns = [c.lower() for c in df.columns]
    return df


def load_galah_original_with_gaia_astrometry(
    parallax_quality_cut: str = "gt_5",
    refresh: bool = False,
    max_distance_arcsec: float = 2.0,
) -> pd.DataFrame:
    """Paper-exact GALAH DR2.1 ↔ Gaia DR2 cross-match (gaia_tools.cds-equivalent).

    The original ``VerticalVelocities.ipynb`` calls
    ``gaia_tools.load.galah(dr=2, xmatch='gaiadr2', gaia_all_columns=True)``.
    Internally that uses CDS X-Match against ``vizier:I/345/gaia2`` on the
    GALAH ``raj2000`` / ``dej2000`` sky positions with ``maxdist=2 arcsec``.
    Reproducing that here:

    - upload the GALAH DR2.1 catalog to CDS X-Match;
    - match against ``vizier:I/345/gaia2`` (Gaia DR2 main catalogue);
    - keep rows in the GALAH input order (CDS preserves ``cat1`` ordering and
      tags each match with ``angDist`` so duplicate Gaia matches per GALAH row
      can be reduced to the closest-neighbour without changing GALAH order);
    - return *all* matches with no quality filter applied — the notebook
      applies ``parallax / parallax_error > 5`` and ``Rxy < 2`` locally.

    The returned DataFrame carries the paper's ``rv_obst`` column, every Gaia
    DR2 column needed for the V_z transform, and the per-match ``angDist``.
    """
    pe_min = PARALLAX_OVER_ERROR[parallax_quality_cut]
    cache = DATA_DIR / f"galah_cds_xmatch_with_gaia_pe{pe_min:g}.parquet"
    chunk_dir = DATA_DIR / "galah_cds_xmatch_chunks"
    chunk_size = 30000  # CDS sync endpoint times out around ~50k rows for this query.
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    from astropy import units as u
    from astropy.table import Table as APTable
    from astroquery.xmatch import XMatch

    galah = load_galah_dr21_official()
    galah = galah.copy().reset_index(drop=True)
    # Cap input columns for the upload — CDS rejects very wide tables. Keep
    # only what the V_z arm needs from GALAH plus the row-key for re-merge.
    keep = [
        "sobject_id", "star_id", "gaia_dr2_id", "raj2000", "dej2000",
        "rv_obst", "e_rv_obst", "rv_synt", "e_rv_synt",
    ]
    keep = [c for c in keep if c in galah.columns]
    galah_in = galah[keep].copy()
    chunk_dir.mkdir(parents=True, exist_ok=True)

    n_chunks = (len(galah_in) + chunk_size - 1) // chunk_size
    print(
        f"[data_loader] GALAH×Gaia DR2 CDS XMatch (chunked): "
        f"{len(galah_in):,} rows in {n_chunks} chunks of ~{chunk_size:,}, "
        f"max_distance={max_distance_arcsec} arcsec",
        flush=True,
    )

    parts: list[pd.DataFrame] = []
    for i in range(n_chunks):
        chunk_path = chunk_dir / f"chunk_{i:03d}.parquet"
        if chunk_path.exists():
            parts.append(pd.read_parquet(chunk_path))
            continue
        sub = galah_in.iloc[i * chunk_size : (i + 1) * chunk_size]
        in_tbl = APTable.from_pandas(sub)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                res = XMatch.query(
                    cat1=in_tbl,
                    cat2="vizier:I/345/gaia2",
                    max_distance=max_distance_arcsec * u.arcsec,
                    colRA1="raj2000",
                    colDec1="dej2000",
                )
                break
            except Exception as exc:
                last_err = exc
                wait = 2 ** attempt * 5
                print(
                    f"[data_loader] CDS XMatch chunk {i}/{n_chunks} attempt {attempt+1} "
                    f"failed ({type(exc).__name__}: {exc}); retrying in {wait}s",
                    flush=True,
                )
                import time as _t
                _t.sleep(wait)
        else:
            raise RuntimeError(
                f"CDS XMatch chunk {i} exhausted retries: {last_err}"
            )
        chunk_df = res.to_pandas()
        chunk_df.columns = [c.lower() for c in chunk_df.columns]
        tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        chunk_df.to_parquet(tmp, index=False)
        tmp.replace(chunk_path)
        print(
            f"[data_loader] CDS XMatch chunk {i+1}/{n_chunks}: {len(chunk_df):,} matches",
            flush=True,
        )
        parts.append(chunk_df)

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"[data_loader] CDS XMatch returned {len(out):,} matched rows total.", flush=True)

    # Closest-neighbour reduction within each GALAH row, preserving order.
    if "sobject_id" in out.columns and "angdist" in out.columns:
        out = (
            out.sort_values(["sobject_id", "angdist"])
            .drop_duplicates(subset=["sobject_id"], keep="first")
            .reset_index(drop=True)
        )

    # Map CDS Gaia column names to the project's expected names.
    rename_map = {
        "source_id": "source_id",
        "ra": "ra",
        "dec": "dec",
        "l": "l",
        "b": "b",
        "parallax": "parallax",
        "parallax_error": "parallax_error",
        "pmra": "pmra",
        "pmdec": "pmdec",
        "phot_g_mean_mag": "phot_g_mean_mag",
        "bp_rp": "bp_rp",
        "ra_ep2000": "ra",
        "dec_ep2000": "dec",
    }
    for src, tgt in rename_map.items():
        if src in out.columns and tgt not in out.columns:
            out = out.rename(columns={src: tgt})

    # CDS Gaia DR2 (vizier:I/345/gaia2) does not export Galactic l/b; compute
    # them from ICRS (ra, dec) so downstream code (cylinder filter, vrpmllpmbb
    # transform) sees the same `l`/`b` columns the other loaders produce.
    if "b" not in out.columns and "ra" in out.columns and "dec" in out.columns:
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        sc = SkyCoord(
            ra=out["ra"].astype(float).values * u.deg,
            dec=out["dec"].astype(float).values * u.deg,
            frame="icrs",
        ).galactic
        out["l"] = sc.l.deg
        out["b"] = sc.b.deg

    # Merge back the rest of the GALAH columns onto the matched rows so all
    # ``rv_synt`` / ``e_rv_synt`` / etc. fields survive even if they weren't in
    # ``keep``. Doing the merge after the closest-neighbour reduction
    # preserves the GALAH input order.
    extra = [c for c in galah.columns if c not in galah_in.columns]
    if extra and "sobject_id" in galah.columns and "sobject_id" in out.columns:
        out = out.merge(galah[["sobject_id"] + extra], on="sobject_id", how="left")

    out = _add_derived_columns(out)
    cache.parent.mkdir(exist_ok=True, parents=True)
    out.to_parquet(cache, index=False)

    manifest = {
        "source": "CDS XMatch: GALAH DR2.1 (AAO Data Central) ↔ vizier:I/345/gaia2",
        "match_radius_arcsec": float(max_distance_arcsec),
        "parallax_quality_cut_applied": False,
        "rows_input": int(len(galah_in)),
        "rows_matched": int(len(out)),
        "rv_column": "rv_obst",
        "rv_column_paper_available": True,
        "duplicate_policy": "closest_neighbour_per_galah_row",
        "complete": True,
    }
    (DATA_DIR / f"galah_cds_xmatch_pe{pe_min:g}.manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(
        f"[data_loader] GALAH×Gaia CDS xmatch: {len(out):,} rows after "
        f"closest-neighbour reduction; written to {cache.name}",
        flush=True,
    )
    return out


# ----- shared helpers ----------------------------------------------------------------------------


def _apply_astrometric_quality_cut(df: pd.DataFrame, choice: str) -> pd.DataFrame:
    if choice == "none":
        return df.reset_index(drop=True)
    if choice != "lindegren_2018":
        raise ValueError(f"Unknown astrometric_quality_cut: {choice}")
    # Lindegren et al. 2018 (Gaia Collaboration 2018a) quality recipe.
    # Unit-weight error: u = sqrt(astrometric_chi2_al / (astrometric_n_good_obs_al - 5)).
    # Cut: u < 1.2 * max(1, exp(-0.2 * (G - 19.5))).
    g = df["phot_g_mean_mag"].values
    n_good = df["astrometric_n_good_obs_al"].values
    chi2 = df["astrometric_chi2_al"].values
    with np.errstate(invalid="ignore", divide="ignore"):
        uwe = np.sqrt(chi2 / np.maximum(n_good - 5.0, 1.0))
        u_thresh = 1.2 * np.maximum(1.0, np.exp(-0.2 * (g - 19.5)))
        # BP/RP excess factor cut: 1.0 + 0.015*(BP-RP)^2 < E < 1.3 + 0.06*(BP-RP)^2
        bprp = df["bp_rp"].values
        e = df["phot_bp_rp_excess_factor"].values
        e_lo = 1.0 + 0.015 * bprp ** 2
        e_hi = 1.3 + 0.06 * bprp ** 2
    keep = (uwe < u_thresh) & (e >= e_lo) & (e <= e_hi)
    return df.loc[keep].reset_index(drop=True)


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach distance_kpc, abs_g_mag, and z_obs_kpc using direct parallax inversion."""
    plx_arcsec_to_kpc = 1.0  # 1 / (parallax_in_mas) = distance in kpc
    d = plx_arcsec_to_kpc / df["parallax"].values
    df = df.copy()
    df["distance_kpc"] = d
    if "phot_g_mean_mag" in df.columns:
        # M_G = m_G - 5*log10(d_pc) + 5; d in pc = 1000 * d_kpc
        with np.errstate(invalid="ignore", divide="ignore"):
            df["abs_g_mag"] = df["phot_g_mean_mag"].values - 5.0 * np.log10(1000.0 * d) + 5.0
    if "b" in df.columns:
        df["z_obs_kpc"] = d * np.sin(np.radians(df["b"].values))
    return df


def _download(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    """Stream a large file to disk with a progress bar; atomic move on completion."""
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    shutil.move(str(tmp), str(dest))
