"""Backfill `embed` into the layer-0 set's records on a GPU; see time_probe/backfill.py (`--help`).

  CUDA_VISIBLE_DEVICES=0 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --limit 3
  CUDA_VISIBLE_DEVICES=0 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --shard 0 --of 2
  CUDA_VISIBLE_DEVICES=1 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --shard 1 --of 2
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time_probe.backfill import main  # noqa: E402


def load_extractor(suite: str):
    """Load the policy once, hooked as during collection; the GPU is touched only here."""
    from time_probe.policy import ActivationRecorder, load_policy
    from time_probe.rollout import policy_extractor

    print(f"loading the policy ({suite})", flush=True)
    bundle = load_policy(suite=suite)
    return policy_extractor(bundle, ActivationRecorder(bundle.policy))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main(sys.argv[1:], load_extractor))
