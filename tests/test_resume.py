"""Rerunning a partially completed manifest runs only the missing rollouts (issue #3)."""

from __future__ import annotations

from types import SimpleNamespace

from time_probe.manifest import pending_jobs


def job(rid, suite="libero_object", task_id=0):
    return SimpleNamespace(rollout_id=rid, suite=suite, task_id=task_id)


def test_nothing_done_runs_everything(tmp_path):
    jobs = [job("a"), job("b")]
    assert [j.rollout_id for j in pending_jobs(jobs, tmp_path)] == ["a", "b"]


def test_jobs_with_a_json_record_are_skipped(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "c.json").write_text("{}")
    jobs = [job("a"), job("b"), job("c"), job("d")]
    assert [j.rollout_id for j in pending_jobs(jobs, tmp_path)] == ["b", "d"]


def test_npz_without_json_is_not_done(tmp_path):
    # save_rollout writes the .json last, so a crash mid-save leaves no .json and the job reruns.
    (tmp_path / "a.npz").write_bytes(b"")
    assert [j.rollout_id for j in pending_jobs([job("a")], tmp_path)] == ["a"]


def test_crashed_job_in_errors_log_is_rerun(tmp_path):
    (tmp_path / "errors.jsonl").write_text('{"rollout_id": "a", "error": "boom"}\n')
    assert [j.rollout_id for j in pending_jobs([job("a")], tmp_path)] == ["a"]


def test_all_done_runs_nothing(tmp_path):
    for rid in "ab":
        (tmp_path / f"{rid}.json").write_text("{}")
    assert pending_jobs([job("a"), job("b")], tmp_path) == []


def test_missing_out_dir_runs_everything(tmp_path):
    assert len(pending_jobs([job("a")], tmp_path / "not_yet")) == 1


def test_pending_grouped_by_suite_then_task_keeping_order_within_task(tmp_path):
    jobs = [
        job("o1_x", "libero_object", 1),
        job("s0", "libero_spatial", 0),
        job("o0_x", "libero_object", 0),
        job("o1_y", "libero_object", 1),
        job("o0_y", "libero_object", 0),
    ]
    assert [j.rollout_id for j in pending_jobs(jobs, tmp_path)] == ["o0_x", "o0_y", "o1_x", "o1_y", "s0"]


def test_limit_caps_the_number_run(tmp_path):
    jobs = [job(f"r{i}") for i in range(5)]
    (tmp_path / "r0.json").write_text("{}")
    assert [j.rollout_id for j in pending_jobs(jobs, tmp_path, limit=2)] == ["r1", "r2"]
