"""
main.py — Unified entry point for the battery capacity prediction pipeline
==========================================================================

Usage:
  python src/main.py                          # training only
  python src/main.py --with-fitting           # ECM re-fitting + training
  python src/main.py --with-diagnosis         # diagnostics + training
  python src/main.py --with-fitting --with-diagnosis  # all three steps

Steps:
  1. [optional] ECM high-quality re-fitting  (ecm_fitter.py)
  2. [optional] ECM data diagnostics         (ecm_diagnosis.py)
  3. Train & evaluate all experiment modes   (train_models.py)
"""

import argparse
import sys
import os

# Ensure src/ is on the path when called as "python src/main.py" from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        description="Battery capacity prediction pipeline"
    )
    parser.add_argument(
        '--with-fitting',
        action='store_true',
        help='Run ECM high-quality re-fitting before training (requires impedance library)',
    )
    parser.add_argument(
        '--with-diagnosis',
        action='store_true',
        help='Run ECM data diagnostics before training',
    )
    args = parser.parse_args()

    # ── Step 1: ECM re-fitting (optional) ─────────────────────────────────
    if args.with_fitting:
        print("\n" + "=" * 65)
        print("Step 1 / 3 — ECM High-Quality Re-fitting")
        print("=" * 65)
        from ecm_fitter import run_ecm_fitting
        run_ecm_fitting()

    # ── Step 2: ECM diagnostics (optional) ────────────────────────────────
    if args.with_diagnosis:
        print("\n" + "=" * 65)
        print("Step 2 / 3 — ECM Data Diagnostics")
        print("=" * 65)
        from ecm_diagnosis import run_diagnosis
        run_diagnosis()

    # ── Step 3: Training +                    ith_fitting, args.with_diagnosis]) + 1
    total    = step_num + (0 if step_num == 1 else 0)  # always last step
    print("\n" + "=" * 65)
    print(f"Step {step_num} — Train & Evaluate (6 experiment modes)")
    print("=" * 65)
    from train_models import train_and_evaluate
    train_and_evaluate()


if __name__ == "__main__":
    main()
