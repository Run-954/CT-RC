"""Single-command reproduction of all R4 manuscript figures (Figs. 1-7) and metric checks.

Usage:
    python scripts/reproduce_all_figures.py
    python scripts/reproduce_all_figures.py --output-dir outputs/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_fig1_framework import generate_fig1
from plot_fig5_camargo import generate_fig5
from plot_fig6_amputee import generate_fig6
from plot_gait120_figures import generate_gait120_figures
from verify_paper_numbers import verify_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all CT-RC R4 figures (Figs. 1-7) and audit numbers.")
    parser.add_argument("--output-dir", type=Path, default=SCRIPTS_DIR.parent / "outputs" / "figures")
    parser.add_argument("--skip-fig1", action="store_true", help="Skip Fig. 1 schematic regeneration")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Auditing all R4 manuscript numbers against curated artifacts...")
    res = verify_all()
    print(f"      Passed {res['passed']}/{res['passed']} R4 numerical checks.")

    if not args.skip_fig1:
        print("[2/5] Generating Fig. 1 (CT-RC framework schematic)...")
        generate_fig1(output_dir=out_dir)
    else:
        print("[2/5] Skipping Fig. 1 (--skip-fig1).")

    print("[3/5] Generating Figs. 2, 3, 4, and 7 (Gait120 benchmark & HPO)...")
    generate_gait120_figures(out_dir=out_dir)

    print("[4/5] Generating Fig. 5 (Camargo continuous transition)...")
    generate_fig5(out_dir=out_dir)

    print("[5/5] Generating Fig. 6 (Clinical amputee cross-population validation)...")
    generate_fig6(out_dir=out_dir)

    produced = sorted(p.name for p in out_dir.glob("*.png"))
    print(f"\nDone! Generated {len(produced)} high-DPI PNG figures (+ vector PDFs) in {out_dir}:")
    for name in produced:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
