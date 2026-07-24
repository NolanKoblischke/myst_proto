"""One-shot CLI to fetch missing APOGEE×Gaia DR2 chunks and rebuild the aggregate.

The APOGEE×Gaia bridge query (``gaiadr2.tmass_best_neighbour`` JOIN
``gaiadr2.gaia_source``) hits frequent server-side 500s on the Gaia archive,
which leaves the chunk cache with gaps. This script reads the chunk dir,
identifies missing chunk indices, retries them, and rewrites the aggregate
parquet + ``manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import (  # noqa: E402
    DATA_DIR,
    PARALLAX_OVER_ERROR,
    _add_derived_columns,
    _launch_gaia_async,
    _retry_chunks_to_completion,
    _write_chunk_manifest,
    load_apogee_dr14,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parallax-quality-cut", default="gt_5", choices=("gt_5", "gt_10"))
    p.add_argument("--chunk-size", type=int, default=4000)
    args = p.parse_args()

    pe_min = PARALLAX_OVER_ERROR[args.parallax_quality_cut]
    chunk_dir = DATA_DIR / "apogee_gaia_chunks" / f"pe{pe_min:g}"
    cache = DATA_DIR / f"apogee_with_gaia_pe{pe_min:g}.parquet"

    apogee = load_apogee_dr14()
    apogee = apogee[apogee["apogee_id"].str.startswith("2M")].copy()
    apogee["tmass_designation"] = apogee["apogee_id"].str.slice(2)
    designations = apogee["tmass_designation"].dropna().unique()
    n_chunks = (len(designations) + args.chunk_size - 1) // args.chunk_size
    print(f"[repair] {n_chunks} expected chunks; existing in {chunk_dir}:")
    existing = sorted(int(f.stem.split("_")[-1]) for f in chunk_dir.glob("chunk_*.parquet"))
    missing = [i for i in range(n_chunks) if i not in set(existing)]
    print(f"  have={len(existing)}, missing={len(missing)}: {missing[:20]}{'…' if len(missing) > 20 else ''}")

    def _fetch(i: int):
        chunk_path = chunk_dir / f"chunk_{i:04d}.parquet"
        if chunk_path.exists():
            return
        ids_chunk = designations[i * args.chunk_size : (i + 1) * args.chunk_size]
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
            tbl = _launch_gaia_async(adql, f"apogee_gaia_chunk_{i}", max_retries=4)
        except RuntimeError as exc:
            print(f"[repair] chunk {i}: {exc}", flush=True)
            return
        df = tbl.to_pandas()
        tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
        df.to_parquet(tmp, index=False)
        tmp.replace(chunk_path)
        print(f"[repair] chunk {i}: {len(df):,} matched", flush=True)

    if missing:
        try:
            _retry_chunks_to_completion(
                chunk_dir,
                missing,
                _fetch,
                label="APOGEE×Gaia repair",
                max_workers=4,
                budget_seconds=20 * 60.0,
            )
        except RuntimeError as exc:
            print(f"[repair] retry budget exhausted: {exc}", flush=True)

    parts: list[pd.DataFrame] = []
    for i in range(n_chunks):
        chunk_path = chunk_dir / f"chunk_{i:04d}.parquet"
        if chunk_path.exists():
            parts.append(pd.read_parquet(chunk_path))
    if not parts:
        raise SystemExit("No chunks at all — cannot rebuild.")
    gaia_df = pd.concat(parts, ignore_index=True)
    merged = apogee.merge(
        gaia_df, on="tmass_designation", how="inner", suffixes=("_apogee", "")
    )
    merged = _add_derived_columns(merged)
    cache.parent.mkdir(exist_ok=True, parents=True)
    merged.to_parquet(cache, index=False)

    _write_chunk_manifest(
        chunk_dir,
        n_chunks,
        lambda i: f"chunk_{i:04d}.parquet",
        source="gaiadr2.tmass_best_neighbour JOIN gaiadr2.gaia_source",
        parallax_quality_cut=args.parallax_quality_cut,
        matched_rows=int(len(merged)),
        unique_source_id_rows=int(merged["source_id"].nunique())
        if "source_id" in merged.columns else None,
        duplicate_policy="match_gaia_tools",
        extra={"rv_column": "vhelio_avg"},
    )
    manifest = json.loads((chunk_dir / "manifest.json").read_text())
    print(f"[repair] complete={manifest['complete']}; matched_rows={manifest['matched_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
