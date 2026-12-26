"""Check bulk collection against its manifest and report success rates and storage (issue #5).

Reads only json metadata and file sizes, never the npz arrays, so it runs on CPU in seconds.

Usage:
  scripts/libero_python.sh scripts/bulk_report.py \\
      --jobs data/bulk/jobs.jsonl --rollouts data/bulk/rollouts --out results/bulk

Writes <out>/bulk_summary.json (everything, including per-task rates and full problem lists)
and <out>/report.md. Exits 1 if any job is missing a record or a record looks wrong.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.bulk_report import PLAN_ESTIMATE_GB, write_bulk_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--estimate-gb", type=float, default=PLAN_ESTIMATE_GB)
    args = ap.parse_args()

    rep = write_bulk_report(args.jobs, args.rollouts, args.out, args.estimate_gb)
    print((args.out / "report.md").read_text())
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
