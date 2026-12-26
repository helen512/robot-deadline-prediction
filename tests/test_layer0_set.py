"""The layer-0 rollout set (issue #15): the rollouts the embed backfill fills and the layer-0
analysis step reads. Successful main-dataset rollouts (noise seed 0, horizon 10) of the fit, val,
tier-1 and tier-2 splits; failures, extra noise seeds, other horizons and tier 3 are left out."""

import json
import shutil

import pytest

from time_probe.analysis.dataset import read_rollouts
from time_probe.analysis.selection import layer0_rollout_ids, layer0_rollouts
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SEEN_SCENES = range(0, 200)  # fit 0-127, val 128-159, tier 1 160-199


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    """Seen task 0 and unseen task 7 across every split, with failures and extra noise seeds; the
    same scenes at another horizon; and tier-3 stock scenes of another suite, all in one folder."""
    root = tmp_path_factory.mktemp("layer0")
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 7), scenes=range(90, 200), fail_rate=0.3,
                                                extra_seed_scenes=range(100, 180), seed=5))
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 7), scenes=range(90, 200), horizon=5, seed=5))
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0,), scenes=range(10), suite="libero_spatial",
                                                perturb=False, seed=5))
    return root


def _expected(root) -> set[str]:
    """The definition, written out from the summaries without the split rule's code."""
    out = set()
    for p in root.glob("*.json"):
        m = json.loads(p.read_text())
        main = m["suite"] == "libero_object" and m["perturb"] and m["noise_seed"] == 0 and m["execution_horizon"] == 10
        if main and m["success"] and (m["task_id"] in (7, 8, 9) or m["scene_id"] in SEEN_SCENES):
            out.add(m["rollout_id"])
    return out


def test_layer0_set_is_the_successful_main_dataset_rollouts_of_fit_val_tier1_and_tier2(records):
    rollouts = read_rollouts(records)
    chosen = rollouts[layer0_rollouts(rollouts)]
    assert set(chosen["rollout_id"]) == _expected(records)
    # Every excluded kind is present in the folder, so the exclusions are exercised.
    excluded = rollouts[~layer0_rollouts(rollouts)]
    assert (~excluded["success"]).any()
    assert (excluded["noise_seed"] != 0).any()
    assert (excluded["execution_horizon"] != 10).any()
    assert (excluded["split"] == "tier3").any()
    assert set(chosen["split"]) == {"fit", "val", "tier1", "tier2"}


def test_layer0_set_is_listed_from_the_summaries_alone(records, tmp_path):
    """No `.npz` is needed (or opened): a folder holding only the summaries lists the same set,
    sorted, which is the order the backfill shards by."""
    for p in records.glob("*.json"):
        shutil.copy(p, tmp_path / p.name)
    assert not list(tmp_path.glob("*.npz"))
    assert layer0_rollout_ids(tmp_path) == sorted(_expected(records))
