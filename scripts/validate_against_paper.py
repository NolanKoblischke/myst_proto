"""Bin-by-bin validation of replicated A(|z|) against paper's published asymmetry.

`references/paper_asym_bin.csv` is the tracked copy of the paper's exact
published combined asymmetry per |z| bin. We compare our output at the same bin
centres and fail if any bin's ΔA exceeds 1.5× paper's σ at that bin.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from recipe_utils import parse_recipe_args
from asymmetry import load_profile_asymmetry

PAPER_ASYM_BIN_PATH = (
    Path(__file__).resolve().parent.parent / "references" / "paper_asym_bin.csv"
)
TOLERANCE_SIGMA = 1.5


def main() -> int:
    def _configure(parser):
        parser.add_argument("--z-sun-pc", type=float, default=20.8,
                            help="Heliocentric→galactocentric shift used for the comparison.")

    args = parse_recipe_args(
        "Compare A(|z|) to paper's Asym_bin.txt.",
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

    if not PAPER_ASYM_BIN_PATH.exists():
        raise SystemExit(f"Required paper reference missing: {PAPER_ASYM_BIN_PATH}")

    paper = np.genfromtxt(PAPER_ASYM_BIN_PATH, delimiter=",", names=True)
    p_z = paper["z_abs_kpc"]
    p_A = paper["A_paper"]
    p_err = paper["A_err_paper"]

    profiles_path = Path(args.out_dir) / "number_count_profiles.h5"
    if not profiles_path.exists():
        raise SystemExit(f"Required upstream {profiles_path} not found.")

    ours = load_profile_asymmetry(
        profiles_path,
        z_sun_pc=args.z_sun_pc,
        n_bootstrap=100000,
        bootstrap_protocol="paper_bug",
    ).combined

    diffs = []
    failures = []
    print(f"{'|z|':>6}  {'paper A':>10}  {'ours A':>10}  {'ΔA':>10}  {'σ_paper':>10}  {'Δ/σ':>7}")
    print("-" * 72)
    for z, pA, oA, pe in zip(p_z, p_A, ours.asymmetry, p_err):
        if not (np.isfinite(pA) and np.isfinite(oA)):
            continue
        delta = pA - oA
        ratio = abs(delta) / max(pe, 1e-9)
        flag = "" if ratio <= TOLERANCE_SIGMA else " ←"
        print(f"{z:6.3f}  {pA:+10.5f}  {oA:+10.5f}  {delta:+10.5f}  {pe:10.5f}  {ratio:7.2f}{flag}")
        diffs.append(delta)
        if ratio > TOLERANCE_SIGMA:
            failures.append((float(z), float(delta), float(ratio)))
    diffs = np.array(diffs)
    print("-" * 72)
    print(
        f"ΔA vs paper Asym_bin.txt: mean {diffs.mean():+.5f}, std {diffs.std():.5f}, "
        f"max |Δ| {np.abs(diffs).max():.5f}; tolerance {TOLERANCE_SIGMA}× paper σ"
    )

    out_dir = Path(args.out_dir)
    md_path = out_dir / "validate_against_paper.md"
    md_path.write_text(
        f"# Replication of paper's published A(|z|) (Asym_bin.txt)\n\n"
        f"Bin-by-bin comparison at z⊙={args.z_sun_pc:.1f} pc.\n\n"
        f"- mean ΔA = {diffs.mean():+.5f}\n"
        f"- std ΔA = {diffs.std():.5f}\n"
        f"- max |ΔA| = {np.abs(diffs).max():.5f}\n"
        f"- failures (Δ/σ > {TOLERANCE_SIGMA}): {len(failures)} of {len(diffs)} bins\n"
    )
    print(f"Wrote {md_path}.")

    if failures:
        print(f"\n=== {len(failures)} bin(s) outside {TOLERANCE_SIGMA}× paper σ ===")
        for z, d, r in failures:
            print(f"  |z|={z:.3f}: ΔA={d:+.5f} ({r:.2f}σ)")
        return 1
    print(f"\nA(|z|) replication: PASSED at every published bin.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
