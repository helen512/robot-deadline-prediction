"""Write a pilot's job list (plan: "Pilot").

Two libero_object tasks, one per stock target slot:
  task 0, alphabet soup (slot A) and task 1, cream cheese (slot B).
For each: 30 perturbed scenes with noise seed 0, plus noise seeds 1-4 on scenes 0-4.
That is 2 x (30 + 20) = 100 rollouts at execution horizon 10.

Pilots run so far:
  data/pilot     2026-11-14, --rect full    (FULL_RECT), 58% success: failed the success criterion
  data/pilot_v2  2026-11-15, --rect target  (TARGET_RECT, the shared smaller rectangle)

Usage: python scripts/make_pilot_jobs.py --rect target --out data/pilot_v2/jobs.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.scene import FULL_RECT, TARGET_RECT  # noqa: E402

SUITE = "libero_object"
TASKS = (0, 1)
N_SCENES = 30
SEED_SCENES = range(5)
EXTRA_SEEDS = (1, 2, 3, 4)
HORIZON = 10
N_INIT_STATES = 50
RECTS = {"full": FULL_RECT, "target": TARGET_RECT}


def job(task_id: int, scene_id: int, noise_seed: int, rect: tuple[float, ...]) -> dict:
    return {
        "rollout_id": f"{SUITE}_t{task_id}_s{scene_id:04d}_n{noise_seed}_h{HORIZON}",
        "suite": SUITE,
        "task_id": task_id,
        "scene_id": scene_id,
        "init_state_id": scene_id % N_INIT_STATES,
        "perturb": True,
        "noise_seed": noise_seed,
        "execution_horizon": HORIZON,
        "target_rect": list(rect),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rect", choices=sorted(RECTS), default="target")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rect = RECTS[args.rect]
    jobs = [job(t, s, 0, rect) for t in TASKS for s in range(N_SCENES)]
    jobs += [job(t, s, n, rect) for t in TASKS for s in SEED_SCENES for n in EXTRA_SEEDS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(f"wrote {len(jobs)} jobs to {args.out} (rect {rect})")


if __name__ == "__main__":
    main()
