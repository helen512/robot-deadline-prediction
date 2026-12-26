"""Score pre-motion predictions and replay two trajectories from LIBERO."""
from pathlib import Path
import numpy as np


def score(z, tier):
    first = z[tier + "_t"] == 0
    missed = ~z[tier + "_y_T168"][first]
    print(f"{tier} | {first.sum()} runs | {missed.sum()} misses")
    result = []
    for model in ("cure", "softmax_only"):
        flag = z[f"{tier}_{model}_T168"][first] < 0.5
        caught = int(flag[missed].sum())
        result.append(caught)
        print(f"{model:12} {caught} caught | recall {flag[missed].mean():.1%} | accuracy {(flag == missed).mean():.1%}")
    return result


def examples(z):
    t = z["tier1_t"]
    duration = z["tier1_task_time"]
    p = z["tier1_cure_T168"]
    for label, mask in [("On time", (duration < 168) & (p > .7)),
                        ("Late", (duration > 168) & np.isfinite(duration) & (p < .3))]:
        rid = z["tier1_rollout"][(t == 0) & mask][0]
        rows = z["tier1_rollout"] == rid
        yield label, rid, duration[rows][0]/20, t[rows]/20, p[rows]


if __name__ == "__main__":
    with np.load(Path(__file__).parent / "results/deadline/predictions.npz") as data:
        assert score(data, "tier1") == [119, 44]
        assert score(data, "tier2") == [84, 16]
        for label, rid, end, times, prob in examples(data):
            print(f"{label} | run {rid} | finished at {end:.2f}s")
            print("  ".join(f"{t:g}s {p:.0%}" for t, p in zip(times, prob)))
