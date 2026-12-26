"""Check one pilot's pass criteria and write a short report (time_probe.pilot_report).

`python -m time_probe.analysis all` regenerates every pilot report; this script does one.

Usage: scripts/libero_python.sh scripts/pilot_report.py --rollouts data/pilot/rollouts --out results/pilot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.pilot_report import write_pilot_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, default=Path("data/pilot/rollouts"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot"))
    args = ap.parse_args()
    write_pilot_report(args.rollouts, args.out)
    print((args.out / "report.md").read_text(), end="")


if __name__ == "__main__":
    main()
