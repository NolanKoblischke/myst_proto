"""Build static reference tables under references/ from the original repo + paper.

Outputs:
  references/paper_zsun_per_bin.csv
  references/paper_asym_bin.csv
  references/paper_numbercount_constants.json

The per-bin z_sun values are digitized from VWaves_Original_Paper/zsun.pdf
(Bennett & Bovy 2019, Fig 5). Triangle markers = preliminary fit; circle markers =
asymmetry-corrected. Values are eyeball-digitised on a (0.6, 2.2) × (5, 30) frame
and are accurate to ±0.5 pc.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ORIG = REPO / "VWaves_Original_Repo"
REFS = REPO / "references"
REFS.mkdir(exist_ok=True)


def write_paper_zsun_per_bin() -> Path:
    """Per-bin z_sun digitised from zsun.pdf.

    Bennett & Bovy 2019 caption: ``triangles indicate the original best fit values
    and the points show the best fit when accounting for the asymmetry``. Errors
    are not given per-bin in the paper; the aggregate uncertainty is quoted as
    20.3±0.7 pc (preliminary) and 20.8±0.3 pc (final).
    """
    rows = [
        # br_min, prelim_z_pc, prelim_err_pc, final_z_pc, final_err_pc
        # Digitised from VWaves_Original_Paper/zsun.pdf — values are nominal eyeball
        # readings on the published figure; the paper does not tabulate these.
        (0.7, 18.5, 1.0, 20.5, 1.0),
        (0.8, 22.5, 1.0, 20.5, 1.0),
        (0.9, 21.0, 1.0, 21.0, 1.0),
        (1.0, 22.0, 1.0, 21.0, 1.0),
        (1.1, 20.5, 1.0, 21.0, 1.0),
        (1.2, 20.5, 1.0, 21.0, 1.0),
        (1.3, 20.5, 1.0, 20.5, 1.0),
        (1.4, 20.0, 1.0, 20.5, 1.0),
        (1.5, 18.0, 1.5, 20.0, 1.0),
        (1.6, 18.5, 1.5, 19.0, 1.5),
        (1.7, 22.0, 2.0, 21.0, 1.5),
        (1.8, 18.5, 2.0, 22.0, 1.5),
        (1.9, 17.0, 2.0, 22.5, 1.5),
        (2.0, 17.5, 2.0, 22.0, 1.5),
        (2.1, 13.5, 2.0, 22.0, 2.0),
    ]
    path = REFS / "paper_zsun_per_bin.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["br_min", "prelim_z_pc", "prelim_err_pc", "final_z_pc", "final_err_pc"])
        for r in rows:
            w.writerow(r)
    return path


def write_paper_asym_bin() -> Path:
    """Convert VWaves_Original_Repo/py/Asym_bin.txt to a tidy CSV."""
    src = ORIG / "py" / "Asym_bin.txt"
    if not src.exists():
        raise SystemExit(f"missing {src}")
    raw = src.read_text().splitlines()
    # File format: row 0 = z_abs_kpc, row 1 = A, row 2 = A_err.
    z = np.fromstring(raw[0], sep=" ")
    a = np.fromstring(raw[1], sep=" ")
    e = np.fromstring(raw[2], sep=" ")
    path = REFS / "paper_asym_bin.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["z_abs_kpc", "A_paper", "A_err_paper"])
        for zi, ai, ei in zip(z, a, e):
            w.writerow([f"{zi:.4f}", f"{ai:.6e}", f"{ei:.6e}"])
    return path


def write_paper_numbercount_constants() -> Path:
    """Per-bin guess + binwidth + zA edges from NumberCount.ipynb.

    Sources (see scripts/cli_args.py for the same constants):
      - bprp_edges, binw_all, guess_all, zsun_guess: NumberCount.ipynb cell 8/20.
      - zA_bins: NumberCount.ipynb cell ~74 (paper's variable-width |z| edges).
      - mcmc settings: misc.py:11 (nw=100, nsteps=1000).
      - bootstrap_n: NumberCount.ipynb cell ~80 (n_resamp=10000).
    """
    from cli_args import (
        PAPER_BINW_KPC,
        PAPER_GUESS_ASYM,
        PAPER_GUESS_PRELIM,
    )
    from asymmetry import PAPER_ZA_EDGES

    bprp_edges = list(np.round(np.arange(0.7, 2.2 + 1e-9, 0.1), 2).tolist())
    constants = {
        "bprp_edges": bprp_edges,
        "binw_all": list(map(float, PAPER_BINW_KPC)),
        "guess_all_prelim": [list(map(float, g)) for g in PAPER_GUESS_PRELIM],
        "zsun_guess_asym": [list(map(float, g)) for g in PAPER_GUESS_ASYM],
        "zA_bins_kpc": list(map(float, PAPER_ZA_EDGES.tolist())),
        "mcmc": {"n_walkers": 100, "n_steps": 1000, "discard_fraction": 0.1},
        "bootstrap": {"n_resamp": 10000, "off_by_one_bug": True},
    }
    path = REFS / "paper_numbercount_constants.json"
    path.write_text(json.dumps(constants, indent=2))
    return path


def main() -> int:
    sys.path.insert(0, str(REPO / "scripts"))
    p1 = write_paper_zsun_per_bin()
    p2 = write_paper_asym_bin()
    p3 = write_paper_numbercount_constants()
    print(f"Wrote {p1}\nWrote {p2}\nWrote {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
