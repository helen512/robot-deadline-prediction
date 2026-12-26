"""Run a list of rollout jobs and save each rollout.

Usage (from any directory; see scripts/libero_python.sh):
  scripts/libero_python.sh scripts/collect.py --jobs data/pilot/jobs.jsonl --out data/pilot/rollouts

Jobs whose `<rollout_id>.json` already exists are skipped, so an interrupted run
can be restarted with the same command. A job that raises is logged to
`<out>/errors.jsonl` and the run continues.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.env import ProbeEnv  # noqa: E402
from time_probe.manifest import pending_jobs  # noqa: E402
from time_probe.policy import ActivationRecorder, load_policy  # noqa: E402
from time_probe.rollout import Job, keep_vlm_layers, run_rollout, save_rollout  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True, help="JSONL file, one Job per line")
    ap.add_argument("--out", type=Path, required=True, help="directory for rollout files")
    ap.add_argument("--limit", type=int, default=None, help="run at most this many pending jobs")
    ap.add_argument("--drop", nargs="*", default=[], choices=["images", "expert", "sim_state", "chunk"],
                    help="arrays not to save (e.g. images expert: about 8 MB instead of 26 MB per record; "
                         "the probes read only vlm and the poses)")
    ap.add_argument("--keep-layers", type=int, nargs="+", default=None,
                    help="VLM layers to keep; the others are zeroed in `vlm`, which keeps its (K, 18, 4, 2048) "
                         "shape so layer indices still hold, and compress to almost nothing. Readers refuse a "
                         "zeroed layer (analysis.dataset). E.g. 5 10 11 17: about a quarter of the record size")
    args = ap.parse_args()

    jobs = [Job.from_dict(json.loads(line)) for line in args.jobs.read_text().splitlines() if line.strip()]
    pending = pending_jobs(jobs, args.out, args.limit)  # grouped by task to reuse one env
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, running {len(pending)}", flush=True)
    if not pending:
        return 0

    suites = {j.suite for j in pending}
    bundle = load_policy(suite=sorted(suites)[0])
    recorder = ActivationRecorder(bundle.policy)

    env, env_key = None, None
    n_ok = n_err = 0
    t_start = time.time()
    for i, job in enumerate(pending, 1):
        try:
            if env_key != (job.suite, job.task_id):
                if env is not None:
                    env.close()
                env, env_key = ProbeEnv(job.suite, job.task_id), (job.suite, job.task_id)
            meta, arrays = run_rollout(env, bundle, recorder, job)
            if args.drop:
                arrays = {k: v for k, v in arrays.items() if k not in args.drop}
                meta = {**meta, "dropped_arrays": sorted(args.drop)}
            if args.keep_layers is not None:
                arrays, meta = keep_vlm_layers(arrays, meta, args.keep_layers)
            save_rollout(args.out, meta, arrays)
            n_ok += 1
            print(
                f"[{i}/{len(pending)}] {job.rollout_id} success={meta['success']} "
                f"task_time={meta['task_time_steps']} wall={meta['wall_s']:.1f}s "
                f"elapsed={(time.time() - t_start) / 60:.1f}min",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001 - one bad job must not stop the batch
            n_err += 1
            args.out.mkdir(parents=True, exist_ok=True)
            with open(args.out / "errors.jsonl", "a") as f:
                f.write(json.dumps({"rollout_id": job.rollout_id, "error": repr(e), "traceback": traceback.format_exc()}) + "\n")
            print(f"[{i}/{len(pending)}] {job.rollout_id} ERROR {e!r}", flush=True)
            if env is not None:
                env.close()
            env, env_key = None, None
    if env is not None:
        env.close()
    print(f"done: {n_ok} saved, {n_err} errors, {(time.time() - t_start) / 60:.1f} min", flush=True)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
