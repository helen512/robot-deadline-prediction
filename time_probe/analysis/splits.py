"""Which rollouts a probe is fitted on and scored on (plan: Evaluation; splits from time_probe.manifest).

Every split is fixed by scene number (`Dataset.rollouts["split"]`). Within a split, the
rollouts that count are the main dataset's (glossary): noise seed 0 at the main execution horizon. Extra
noise seeds (noise floor) and other horizons (chunking experiment) are therefore never fitted on.
Failed rollouts count toward a split's success rate but have no task time, so they are neither
fitted on nor scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..manifest import HORIZON


def in_split(rollouts: pd.DataFrame, split: str) -> np.ndarray:
    """Main-dataset rollouts of `split`, failed ones included."""
    return (
        (rollouts["split"] == split) & (rollouts["noise_seed"] == 0) & (rollouts["execution_horizon"] == HORIZON)
    ).to_numpy()


def successful(rollouts: pd.DataFrame, split: str) -> np.ndarray:
    """Successful main-dataset rollouts of `split`: the ones fitted on (split "fit") or scored (any
    other split)."""
    return in_split(rollouts, split) & rollouts["success"].to_numpy(bool)


def success_rates(rollouts: pd.DataFrame) -> dict[str, dict]:
    """Per split: rollouts, successes and success rate, over main-dataset rollouts."""
    out = {}
    for split in sorted(rollouts["split"].unique()):
        mask = in_split(rollouts, split)
        n, k = int(mask.sum()), int(rollouts["success"].to_numpy(bool)[mask].sum())
        if n:
            out[split] = {"n_rollouts": n, "n_success": k, "success_rate": k / n}
    return out
