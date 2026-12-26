"""Median inference latency of the policy with model compilation on and no activation hooks
(plan: Action-chunking experiment, deployment time).

Rollouts are collected with hooks, which need compilation off, so their `infer_ms` is not the
deployment latency. This script loads the policy with `compile_model=True` (the checkpoint's
compile mode), feeds it the saved policy inputs of a few bulk rollouts, and times each
`predict_action_chunk` call (one inference: 10 denoising steps, one 50-step chunk) with CUDA
synchronisation, as `ActivationRecorder` times `infer_ms`. Preprocessing is done beforehand and
not timed. The same calls are also timed without compilation (and without hooks), for reference.

  CUDA_VISIBLE_DEVICES=0 scripts/libero_python.sh scripts/latency.py --out results/latency/latency.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path("data/bulk/rollouts")
# One tier-1 rollout per seen task, all inference steps of each.
SOURCES = tuple(f"libero_object_t{t}_s0190_n0_h10" for t in range(7))


def load_inputs(root: Path, ids: tuple[str, ...]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for rid in ids:
        meta = json.loads((root / f"{rid}.json").read_text())
        with np.load(root / f"{rid}.npz") as z:
            images, state = z["images"], z["state"]
        out += [(meta["instruction"], images[k], state[k]) for k in range(len(images))]
    return out


def time_calls(compile_model: bool, inputs, warmup: int, n_timed: int, seed: int) -> dict:
    import torch
    from lerobot.utils.random_utils import set_seed

    from time_probe.policy import load_policy
    from time_probe.rollout import _policy_batch

    t_load = time.perf_counter()
    bundle = load_policy("libero_object", compile_model=compile_model)
    load_s = time.perf_counter() - t_load
    batches = [
        _policy_batch(bundle, {"pixels": {"image": img[0], "image2": img[1]}, "agent_pos": st}, task)
        for task, img, st in inputs
    ]
    set_seed(seed)
    ms = []
    t_warm = time.perf_counter()
    for i in range(warmup + n_timed):
        if i == warmup:
            warmup_s = time.perf_counter() - t_warm
        batch = batches[i % len(batches)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            bundle.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000.0)
    timed = np.array(ms[warmup:])
    result = {
        "compile_model": compile_model,
        "compile_mode": bundle.policy.config.compile_mode if compile_model else None,
        "median_ms": float(np.median(timed)),
        "mean_ms": float(timed.mean()),
        "p10_ms": float(np.quantile(timed, 0.1)),
        "p90_ms": float(np.quantile(timed, 0.9)),
        "max_ms": float(timed.max()),
        "n_timed": int(len(timed)),
        "n_warmup": warmup,
        "warmup_ms": [float(x) for x in ms[:warmup]],
        "load_s": load_s,
        "warmup_s": warmup_s,
    }
    del bundle, batches
    torch.cuda.empty_cache()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="json file to write")
    ap.add_argument("--root", type=Path, default=ROOT, help="rollout records to take policy inputs from")
    ap.add_argument("--warmup", type=int, default=10, help="untimed calls first (compilation happens here)")
    ap.add_argument("--n-timed", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch

    inputs = load_inputs(args.root, SOURCES)
    print(f"{len(inputs)} policy inputs from {len(SOURCES)} rollouts", flush=True)
    runs = {}
    for name, compile_model in (("eager", False), ("compiled", True)):
        runs[name] = time_calls(compile_model, inputs, args.warmup, args.n_timed, args.seed)
        print(name, json.dumps({k: v for k, v in runs[name].items() if k != "warmup_ms"}), flush=True)
    result = {
        "latency_ms": runs["compiled"]["median_ms"],
        "definition": "median wall time of one predict_action_chunk call (10 denoising steps, chunk of 50), "
        "compile_model=True, no activation hooks, batch size 1, inputs already preprocessed, CUDA synchronised",
        "compiled": runs["compiled"],
        "eager_no_hooks": runs["eager"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "host": platform.node(),
        "sources": {"root": str(args.root), "rollout_ids": list(SOURCES), "n_inputs": len(inputs)},
        "date": time.strftime("%Y-%m-%d"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"latency (compiled, median) {result['latency_ms']:.1f} ms; eager {runs['eager']['median_ms']:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
