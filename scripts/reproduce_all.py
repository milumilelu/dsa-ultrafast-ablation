"""Master reproduction runner for the OLT manuscript.

Usage:
    python scripts/reproduce_all.py
"""
from __future__ import annotations

import time
from pathlib import Path

from run_tier1_analytical import run_tier1
from run_tier2_ml_and_uq import run_tier2
from verify_manuscript_numbers import verify_all

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    t0 = time.time()
    print("=== Reproducing OLT Manuscript Results (DSA + PG-GPR) ===")
    run_tier1(OUTPUT_DIR)
    run_tier2(OUTPUT_DIR)
    verify_all(OUTPUT_DIR)
    print(f"\n=== ALL REPRODUCTION & VERIFICATION CHECKS PASSED ({time.time() - t0:.1f}s) ===")


if __name__ == "__main__":
    main()
