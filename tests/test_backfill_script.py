"""The embed backfill command (time_probe.backfill.main, run on a GPU by scripts/backfill_embed.py),
tested on CPU through its entry point with synthetic records and a fake extractor.

The records directory holds the layer-0 set (successful main-dataset rollouts of fit, val, tier 1
and tier 2) and records outside it (failures, extra noise seeds, tier-3 stock scenes), all
stripped of `embed` as records collected before the layer-0 hook are.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from test_backfill import FakeExtractor, known_embed, strip_embed

from time_probe.analysis.dataset import read_rollouts
from time_probe.analysis.selection import layer0_rollout_ids
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.backfill import main


@pytest.fixture
def records(tmp_path) -> Path:
    out = tmp_path / "rollouts"
    write_synthetic_dataset(out, SyntheticSpec(tasks=(0, 7), scenes=range(120, 170), fail_rate=0.3,
                                               extra_seed_scenes=range(160, 163), width=8, seed=3))
    write_synthetic_dataset(out, SyntheticSpec(tasks=(0,), scenes=range(3), suite="libero_spatial",
                                               perturb=False, width=8, seed=3))
    for p in out.glob("*.npz"):
        strip_embed(p)
    return out


def has_embed(records: Path, rid: str) -> bool:
    with np.load(records / f"{rid}.npz") as z:
        return "embed" in z.files


def summaries(records: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((records / "backfill_embed").glob("*.json"))]


class Loader:
    """Stands in for loading the policy: returns a fake extractor, and counts the loads."""

    def __init__(self, records: Path, vlm_error: dict[str, float] | None = None):
        self.extractor = FakeExtractor(records, vlm_error)
        self.suites: list[str] = []

    def __call__(self, suite: str) -> FakeExtractor:
        self.suites.append(suite)
        return self.extractor


def test_one_shard_fills_exactly_the_layer0_set_with_the_extractors_embed(records):
    layer0 = layer0_rollout_ids(records)
    others = sorted(set(read_rollouts(records)["rollout_id"]) - set(layer0))
    assert layer0 and others

    loader = Loader(records)
    assert main([str(records)], load_extractor=loader) == 0

    assert loader.suites == ["libero_object"]
    for rid in layer0:
        with np.load(records / f"{rid}.npz") as z:
            meta = json.loads(str(z["meta"]))
            np.testing.assert_array_equal(z["embed"], known_embed(meta, len(z["infer_step"])))
    assert not any(has_embed(records, rid) for rid in others)
    (summary,) = summaries(records)
    assert (summary["filled"], summary["skipped"], summary["rejected"]) == (len(layer0), 0, {})


def test_shards_split_the_sorted_layer0_set_by_position_and_keep_separate_summaries(records):
    layer0 = layer0_rollout_ids(records)
    rollouts_before = read_rollouts(records)

    loaders = [Loader(records) for _ in range(3)]
    for k, loader in enumerate(loaders):
        assert main([str(records), "--shard", str(k), "--of", "3"], load_extractor=loader) == 0

    for k, loader in enumerate(loaders):
        assert loader.extractor.calls == layer0[k::3]
    assert all(has_embed(records, rid) for rid in layer0)
    by_shard = {(s["shard"], s["n_shards"]): s for s in summaries(records)}
    assert sorted(by_shard) == [(0, 3), (1, 3), (2, 3)]
    for k in range(3):
        assert by_shard[k, 3]["ids_attempted"] == layer0[k::3]
        assert by_shard[k, 3]["filled"] == len(layer0[k::3])
    # The summaries do not look like records to anything that lists the records directory.
    assert read_rollouts(records).equals(rollouts_before)
    assert layer0_rollout_ids(records) == layer0


def test_a_limited_trial_attempts_the_first_records_of_its_shard_and_a_full_rerun_skips_them(records):
    shard1 = layer0_rollout_ids(records)[1::2]

    trial = Loader(records)
    assert main([str(records), "--shard", "1", "--of", "2", "--limit", "3"], load_extractor=trial) == 0
    full = Loader(records)
    assert main([str(records), "--shard", "1", "--of", "2"], load_extractor=full) == 0

    assert trial.extractor.calls == shard1[:3]
    assert full.extractor.calls == shard1[3:]
    first, second = sorted(summaries(records), key=lambda s: s["limit"] is None)
    assert (first["limit"], first["ids_attempted"], first["filled"], first["skipped"]) == (3, shard1[:3], 3, 0)
    assert (second["limit"], second["filled"], second["skipped"]) == (None, len(shard1) - 3, 3)


def test_a_rejected_record_is_listed_with_its_deviation_in_tolerance_units_and_fails_the_run(records):
    layer0 = layer0_rollout_ids(records)
    bad, slightly_off = layer0[2], layer0[4]
    loader = Loader(records, vlm_error={bad: 0.05, slightly_off: 2**-10})

    assert main([str(records)], load_extractor=loader) == 1

    assert not has_embed(records, bad)
    assert all(has_embed(records, rid) for rid in layer0 if rid != bad)
    (summary,) = summaries(records)
    assert (summary["filled"], list(summary["rejected"])) == (len(layer0) - 1, [bad])
    assert summary["rejected"][bad] > 1
    assert summary["max_deviation"] == summary["rejected"][bad]
    assert 0 < summary["deviations"][slightly_off] <= 1
    assert set(summary["deviations"]) == set(layer0)
    assert "tolerance" in summary["deviation_unit"] and "<= 1" in summary["deviation_unit"]


def test_rerunning_a_finished_shard_does_not_load_the_policy(records):
    main([str(records), "--shard", "0", "--of", "2"], load_extractor=Loader(records))
    rerun = Loader(records)

    assert main([str(records), "--shard", "0", "--of", "2"], load_extractor=rerun) == 0

    assert rerun.suites == []
    shard0 = layer0_rollout_ids(records)[0::2]
    assert sorted((s["filled"], s["skipped"]) for s in summaries(records)) == [(0, len(shard0)), (len(shard0), 0)]


def test_a_record_whose_replay_raises_is_listed_and_the_others_still_fill(records):
    layer0 = layer0_rollout_ids(records)
    broken = layer0[1]
    loader = Loader(records)
    fake = loader.extractor

    def flaky(meta, images, state):
        if meta["rollout_id"] == broken:
            raise RuntimeError("CUDA error: an illegal memory access")
        return fake(meta, images, state)

    loader.extractor = flaky
    assert main([str(records)], load_extractor=loader) == 1

    assert not has_embed(records, broken)
    assert all(has_embed(records, rid) for rid in layer0 if rid != broken)
    (summary,) = summaries(records)
    assert list(summary["errors"]) == [broken] and "illegal memory access" in summary["errors"][broken]
    assert summary["filled"] == len(layer0) - 1


def test_a_shard_outside_0_to_n_is_refused(records):
    with pytest.raises(SystemExit):
        main([str(records), "--shard", "2", "--of", "2"], load_extractor=Loader(records))
    assert not (records / "backfill_embed").exists()


def test_the_gpu_script_prints_its_help_without_a_gpu():
    script = Path(__file__).resolve().parents[1] / "scripts" / "backfill_embed.py"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "--shard" in done.stdout and "--limit" in done.stdout and "layer-0" in done.stdout


def test_progress_is_printed_for_every_record(records, capsys):
    layer0 = layer0_rollout_ids(records)
    main([str(records), "--limit", "2"], load_extractor=Loader(records))
    main([str(records), "--limit", "3"], load_extractor=Loader(records, vlm_error={layer0[2]: 0.05}))

    lines = capsys.readouterr().out.splitlines()
    for i, (rid, outcome) in enumerate([(layer0[0], "skipped"), (layer0[1], "skipped"), (layer0[2], "rejected")], 1):
        assert any(line.startswith(f"[{i}/3] {rid} {outcome}") for line in lines), (rid, outcome)
    assert any(line.startswith(f"[2/2] {layer0[1]} filled") for line in lines)


def test_the_summary_describes_the_run(records):
    layer0 = layer0_rollout_ids(records)
    with np.load(records / f"{layer0[0]}.npz") as z:
        k0 = len(z["infer_step"])
    main([str(records), "--limit", "1"], load_extractor=Loader(records))
    for p in (records / "backfill_embed").glob("*.json"):
        p.unlink()

    main([str(records), "--shard", "0", "--of", "2", "--limit", "5"], load_extractor=Loader(records))

    (summary,) = summaries(records)
    replayed = layer0[0::2][1:5]
    steps = 0
    for rid in replayed:
        with np.load(records / f"{rid}.npz") as z:
            steps += len(z["infer_step"])
    assert summary["records_dir"] == str(records)
    assert summary["feature"] == "embed"
    assert summary["layer0_set_size"] == len(layer0)
    assert summary["inference_steps"] == steps
    assert summary["inference_steps_attempted"] == steps + k0
    started, finished = (datetime.fromisoformat(summary[k]) for k in ("started", "finished"))
    assert started <= finished and started.tzinfo is not None
    assert 0 <= summary["wall_s"] <= (finished - started).total_seconds() + 1
