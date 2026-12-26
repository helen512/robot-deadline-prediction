"""Seam-1 tests of the embed backfill (time_probe.rollout.backfill_embed) on CPU.

Records are synthetic, written in the rollout record format and stripped of `embed`, as records
collected before the layer-0 hook are. The fake extractor stands in for replaying a record through
the policy: it returns the record's stored `vlm` and a known `embed`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.rollout import backfill_embed


def strip_embed(path: Path) -> None:
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k != "embed"}
    tmp = path.with_name(f".{path.stem}.strip.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


@pytest.fixture
def records(tmp_path) -> tuple[Path, list[str]]:
    """Six records without `embed`; returns (directory, rollout ids)."""
    out = tmp_path / "rollouts"
    ids = write_synthetic_dataset(out, SyntheticSpec(tasks=(0, 1), scenes=range(3), fail_rate=0.0, width=8))
    for rid in ids:
        strip_embed(out / f"{rid}.npz")
    return out, sorted(ids)


def known_embed(meta: dict, k: int) -> np.ndarray:
    """A distinct, recognisable embed per record and inference step."""
    base = 10.0 * meta["task_id"] + meta["scene_id"]
    return (base + np.arange(k)[:, None, None] * np.ones((k, 4, 8))).astype(np.float16)


class FakeExtractor:
    """Returns the stored `vlm`, scaled by `1 + vlm_error[rollout id]`, and `known_embed`; records each call."""

    def __init__(self, records_dir: Path, vlm_error: dict[str, float] | None = None):
        self.records_dir = records_dir
        self.vlm_error = vlm_error or {}
        self.calls: list[str] = []

    def __call__(self, meta: dict, images: np.ndarray, state: np.ndarray) -> dict[str, np.ndarray]:
        rid = meta["rollout_id"]
        self.calls.append(rid)
        with np.load(self.records_dir / f"{rid}.npz") as z:
            vlm = (z["vlm"].astype(np.float32) * (1 + self.vlm_error.get(rid, 0.0))).astype(np.float16)
        k = len(images)
        assert len(state) == k
        return {"vlm": vlm, "embed": known_embed(meta, k), "expert": None, "chunk": None}


def read(records_dir: Path, rid: str) -> dict[str, np.ndarray]:
    with np.load(records_dir / f"{rid}.npz") as z:
        return {k: z[k] for k in z.files}


def test_only_requested_records_gain_embed_equal_to_the_extractors_output(records):
    out, ids = records
    requested, others = ids[:4], ids[4:]

    backfill_embed(out, requested, FakeExtractor(out))

    for rid in requested:
        arrays = read(out, rid)
        meta = json.loads(str(arrays["meta"]))
        k = len(arrays["infer_step"])
        np.testing.assert_array_equal(arrays["embed"], known_embed(meta, k))
        assert arrays["embed"].dtype == np.float16
    for rid in others:
        assert "embed" not in read(out, rid)


def test_every_other_array_the_embedded_metadata_and_the_summary_json_are_unchanged(records):
    out, ids = records
    before = {rid: read(out, rid) for rid in ids}
    json_before = {rid: (out / f"{rid}.json").read_bytes() for rid in ids}
    json_mtime = {rid: (out / f"{rid}.json").stat().st_mtime_ns for rid in ids}

    backfill_embed(out, ids, FakeExtractor(out))

    for rid in ids:
        after = read(out, rid)
        assert set(after) == set(before[rid]) | {"embed"}
        for key, value in before[rid].items():
            assert after[key].dtype == value.dtype, key
            np.testing.assert_array_equal(after[key], value, err_msg=key)
        assert (out / f"{rid}.json").read_bytes() == json_before[rid]
        assert (out / f"{rid}.json").stat().st_mtime_ns == json_mtime[rid]


def test_a_rerun_skips_filled_records_without_calling_the_extractor(records):
    out, ids = records
    first = backfill_embed(out, ids[:2], FakeExtractor(out))
    assert (first.filled, first.skipped, first.rejected) == (2, 0, {})
    filled_bytes = {rid: (out / f"{rid}.npz").read_bytes() for rid in ids[:2]}

    again = FakeExtractor(out)
    second = backfill_embed(out, ids, again)

    assert sorted(again.calls) == ids[2:]
    assert (second.filled, second.skipped, second.rejected) == (4, 2, {})
    for rid in ids[:2]:
        assert (out / f"{rid}.npz").read_bytes() == filled_bytes[rid]


def test_a_vlm_mismatch_leaves_the_record_unchanged_and_logs_its_id_and_deviation(records, caplog):
    out, ids = records
    bad = ids[1]
    before = (out / f"{bad}.npz").read_bytes()

    with caplog.at_level("WARNING", logger="time_probe.rollout"):
        result = backfill_embed(out, ids, FakeExtractor(out, vlm_error={bad: 0.05}))

    assert (out / f"{bad}.npz").read_bytes() == before
    assert (result.filled, result.skipped) == (5, 0)
    assert list(result.rejected) == [bad]
    assert result.rejected[bad] > 1  # in units of the float16 tolerance
    assert result.max_deviation == result.rejected[bad]
    assert any(bad in r.getMessage() and f"{result.rejected[bad]:.3g}" in r.getMessage() for r in caplog.records)


def test_a_vlm_deviation_within_float16_rounding_passes(records):
    out, ids = records
    result = backfill_embed(out, ids, FakeExtractor(out, vlm_error={ids[0]: 2**-10}))

    assert (result.filled, result.rejected) == (6, {})
    assert 0 < result.max_deviation <= 1
    assert "embed" in read(out, ids[0])


def test_no_temporary_files_are_left_behind(records):
    out, ids = records
    backfill_embed(out, ids, FakeExtractor(out, vlm_error={ids[2]: 0.05}))
    backfill_embed(out, ids, FakeExtractor(out))

    expected = {f"{rid}{ext}" for rid in ids for ext in (".npz", ".json")}
    assert {p.name for p in out.iterdir()} == expected
