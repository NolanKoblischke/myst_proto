"""Patient retry of the four APOGEE×Gaia chunks the Gaia archive keeps rejecting.

Chunks 22, 30, 58, 61 hit ``Path does not exists`` 500s on every attempt during
``repair_apogee_gaia_chunks.py``. These are server-side storage races; the only
remedy is wall-clock patience. This script cycles through the missing chunk
list indefinitely with a moderate per-attempt retry budget and a short cooldown
between cycles, then rebuilds the aggregate parquet + manifest each cycle so a
parallel reader sees the latest state.

Stops when (a) all targeted chunks land, or (b) the wall-clock budget elapses.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import (  # noqa: E402
    DATA_DIR,
    PARALLAX_OVER_ERROR,
    _add_derived_columns,
    _launch_gaia_async,
    _write_chunk_manifest,
    load_apogee_dr14,
)


def _rebuild_aggregate(chunk_dir: Path, n_chunks: int, apogee: pd.DataFrame, cache: Path,
                       parallax_quality_cut: str) -> dict:
    parts: list[pd.DataFrame] = []
    for i in range(n_chunks):
        p = chunk_dir / f"chunk_{i:04d}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p))
    if not parts:
        return {"complete": False, "matched_rows": 0}
    gaia_df = pd.concat(parts, ignore_index=True)
    merged = apogee.merge(gaia_df, on="tmass_designation", how="inner",
                          suffixes=("_apogee", ""))
    merged = _add_derived_columns(merged)
    cache.parent.mkdir(parents=True, exist_ok=True)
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
        extra={"rv_column": "vhelio_avg"},
    )
    return json.loads((chunk_dir / "manifest.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parallax-quality-cut", default="gt_5", choices=("gt_5", "gt_10"))
    ap.add_argument("--chunk-size", type=int, default=4000)
    ap.add_argument("--targets", default="22,30,58,61",
                    help="Comma-separated chunk indices to keep retrying.")
    ap.add_argument("--budget-hours", type=float, default=4.0)
    ap.add_argument("--cycle-cooldown-s", type=float, default=120.0)
    ap.add_argument("--per-attempt-retries", type=int, default=2,
                    help="`max_retries` for each individual chunk attempt within a cycle.")
    args = ap.parse_args()

    targets = [int(x) for x in args.targets.split(",") if x.strip()]
    pe_min = PARALLAX_OVER_ERROR[args.parallax_quality_cut]
    chunk_dir = DATA_DIR / "apogee_gaia_chunks" / f"pe{pe_min:g}"
    cache = DATA_DIR / f"apogee_with_gaia_pe{pe_min:g}.parquet"

    apogee = load_apogee_dr14()
    apogee = apogee[apogee["apogee_id"].str.startswith("2M")].copy()
    apogee["tmass_designation"] = apogee["apogee_id"].str.slice(2)
    designations = apogee["tmass_designation"].dropna().unique()
    n_chunks = (len(designations) + args.chunk_size - 1) // args.chunk_size

    deadline = time.time() + args.budget_hours * 3600.0
    cycle = 0
    while time.time() < deadline:
        missing = [i for i in targets if not (chunk_dir / f"chunk_{i:04d}.parquet").exists()]
        if not missing:
            print(f"[straggler] all targets present ({targets}) — rebuilding aggregate.", flush=True)
            m = _rebuild_aggregate(chunk_dir, n_chunks, apogee, cache, args.parallax_quality_cut)
            print(f"[straggler] complete={m['complete']}; matched_rows={m['matched_rows']}", flush=True)
            return 0
        cycle += 1
        rem_s = deadline - time.time()
        print(f"[straggler] cycle {cycle}: {len(missing)} missing {missing}; "
              f"remaining budget {rem_s/60:.0f} min", flush=True)
        for i in missing:
            chunk_path = chunk_dir / f"chunk_{i:04d}.parquet"
            if chunk_path.exists():
                continue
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
                tbl = _launch_gaia_async(
                    adql, f"apogee_gaia_chunk_{i}",
                    max_retries=args.per_attempt_retries,
                )
            except RuntimeError as exc:
                print(f"[straggler] chunk {i}: {exc}", flush=True)
                continue
            df = tbl.to_pandas()
            tmp = chunk_path.with_suffix(chunk_path.suffix + ".part")
            df.to_parquet(tmp, index=False)
            tmp.replace(chunk_path)
            print(f"[straggler] chunk {i}: {len(df):,} matched — written.", flush=True)
            # Rebuild aggregate after each successful chunk so concurrent readers
            # see the new merge as soon as it's available.
            m = _rebuild_aggregate(chunk_dir, n_chunks, apogee, cache, args.parallax_quality_cut)
            print(f"[straggler] aggregate now: complete={m['complete']}, "
                  f"matched_rows={m['matched_rows']:,}", flush=True)

        still_missing = [i for i in targets if not (chunk_dir / f"chunk_{i:04d}.parquet").exists()]
        if not still_missing:
            print("[straggler] all targets recovered.", flush=True)
            return 0
        cooldown = min(args.cycle_cooldown_s, deadline - time.time())
        if cooldown > 0:
            print(f"[straggler] sleeping {cooldown:.0f}s before next cycle", flush=True)
            time.sleep(cooldown)

    missing_final = [i for i in targets if not (chunk_dir / f"chunk_{i:04d}.parquet").exists()]
    print(f"[straggler] budget exhausted; missing={missing_final}", flush=True)
    _rebuild_aggregate(chunk_dir, n_chunks, apogee, cache, args.parallax_quality_cut)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
