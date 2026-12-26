"""Write job lists for collection sets (split rules: time_probe/manifest.py).

Writes <out>/jobs.jsonl with every job, and with --shards N also <out>/jobs.shard<k>.jsonl,
one per GPU. Shards hold whole (suite, task) groups, so each collect.py process keeps
reusing one environment per task, and are balanced by estimated run time.
All shards write into the same rollout folder; collect.py skips finished rollouts.

Usage:
  python scripts/make_jobs.py --out data/bulk --shards 2                 # seen, unseen, seeds, tier3
  python scripts/make_jobs.py --sets chunking --out data/chunking
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.manifest import ALL_SETS, BULK_SETS, jobs_for  # noqa: E402

# Rough wall seconds per rollout, from the pilots (libero_10 has a 520-step limit).
EST_S = {"libero_10": 25.0}
EST_S_DEFAULT = 11.0


def write(path: Path, jobs: list[dict]) -> None:
    path.write_text("".join(json.dumps(j) + "\n" for j in jobs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=ALL_SETS, default=list(BULK_SETS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    jobs = [j for s in args.sets for j in jobs_for(s)]
    ids = [j["rollout_id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate rollout ids"
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "jobs.jsonl", jobs)
    print(f"wrote {len(jobs)} jobs to {args.out / 'jobs.jsonl'}: {dict(Counter(j['set'] for j in jobs))}")

    if args.shards > 1:
        groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for j in jobs:
            groups[(j["suite"], j["task_id"])].append(j)
        cost = {k: len(v) * EST_S.get(k[0], EST_S_DEFAULT) for k, v in groups.items()}
        shards: list[list[dict]] = [[] for _ in range(args.shards)]
        load = [0.0] * args.shards
        for k in sorted(groups, key=lambda k: -cost[k]):
            i = load.index(min(load))
            shards[i] += groups[k]
            load[i] += cost[k]
        for i, sh in enumerate(shards):
            write(args.out / f"jobs.shard{i}.jsonl", sh)
            print(f"  shard {i}: {len(sh)} jobs, about {load[i] / 3600:.1f} h")


if __name__ == "__main__":
    main()
