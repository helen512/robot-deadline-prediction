"""Check a collection run against its manifest and summarise the records.

Reads only the `<rollout_id>.json` metadata files, `errors.jsonl` and file sizes; never the
npz arrays. A job "has a record" when its json exists (save_rollout writes it last).
"""

from __future__ import annotations

import json
from pathlib import Path

from .manifest import jobs_for

# Fields a record must share with the job that produced it.
JOB_FIELDS = ("suite", "task_id", "scene_id", "noise_seed", "execution_horizon")
# The plan's original storage estimate for the bulk set (plandoc/2026-11-14-time-probe-plan.md).
PLAN_ESTIMATE_GB = 10.0


def _rate(n_success: int, n_records: int) -> float | None:
    return n_success / n_records if n_records else None


def _tally(groups: dict, key: str, rec: dict | None) -> None:
    g = groups.setdefault(key, {"n_jobs": 0, "n_records": 0, "n_success": 0})
    g["n_jobs"] += 1
    if rec is not None:
        g["n_records"] += 1
        g["n_success"] += bool(rec["success"])


def _finish(groups: dict) -> dict:
    for g in groups.values():
        g["success_rate"] = _rate(g["n_success"], g["n_records"])
    return groups


def _error_log(rollout_dir: Path) -> list[dict]:
    path = rollout_dir / "errors.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _storage(rollout_dir: Path, rollout_ids: list[str], estimate_gb: float) -> dict:
    """Bytes on disk for the given records (json + npz), from file sizes only."""
    npz_paths = [rollout_dir / f"{r}.npz" for r in rollout_ids]
    npz = [p.stat().st_size if p.exists() else 0 for p in npz_paths]
    js = [(rollout_dir / f"{r}.json").stat().st_size for r in rollout_ids]
    total = sum(npz) + sum(js)
    n = len(rollout_ids)
    return {
        "n_records": n,
        "n_records_without_npz": sum(1 for b in npz if b == 0),
        "total_bytes": total,
        "total_gb": total / 1e9,
        "bytes_per_record_mean": total / n if n else None,
        "npz_bytes_min": min(npz) if npz else None,
        "npz_bytes_max": max(npz) if npz else None,
        "estimate_gb": estimate_gb,
        "ratio_to_estimate": total / 1e9 / estimate_gb,
    }


def summarize(jobs: list[dict], rollout_dir: Path, estimate_gb: float = PLAN_ESTIMATE_GB) -> dict:
    rollout_dir = Path(rollout_dir)
    records: dict[str, dict] = {}
    missing: list[str] = []
    for j in jobs:
        path = rollout_dir / f"{j['rollout_id']}.json"
        if path.exists():
            records[j["rollout_id"]] = json.loads(path.read_text())
        else:
            missing.append(j["rollout_id"])

    per_set: dict[str, dict] = {}
    per_task: dict[str, dict] = {}
    mismatched: list[dict] = []
    inconsistent: list[str] = []
    for j in jobs:
        rid = j["rollout_id"]
        rec = records.get(rid)
        _tally(per_set, j["set"], rec)
        _tally(per_task.setdefault(j["set"], {}), f"{j['suite']}/t{j['task_id']}", rec)
        if rec is None:
            continue
        for field in JOB_FIELDS:
            if rec.get(field) != j[field]:
                mismatched.append({"rollout_id": rid, "field": field, "job": j[field], "record": rec.get(field)})
        if bool(rec["success"]) != (rec.get("task_time_steps") is not None):
            inconsistent.append(rid)

    errors = _error_log(rollout_dir)
    last_error = {e["rollout_id"]: e for e in errors}  # the latest entry per job wins
    crashed = [{"rollout_id": rid, "error": last_error[rid].get("error")} for rid in missing if rid in last_error]

    return {
        "n_jobs": len(jobs),
        "n_records": len(records),
        "missing": missing,
        "crashed": crashed,
        "n_error_log_entries": len(errors),
        "mismatched": mismatched,
        "inconsistent": inconsistent,
        "storage": _storage(rollout_dir, list(records), estimate_gb),
        "per_set": _finish(per_set),
        "per_task": {s: _finish(g) for s, g in per_task.items()},
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _rate_table(groups: dict, label: str) -> list[str]:
    lines = [f"| {label} | jobs | records | successes | success rate |", "|---|---:|---:|---:|---:|"]
    for k, g in groups.items():
        lines.append(f"| {k} | {g['n_jobs']} | {g['n_records']} | {g['n_success']} | {_pct(g['success_rate'])} |")
    return lines


def render(rep: dict, jobs_path: Path, rollouts: Path) -> str:
    st = rep["storage"]
    problems = {k: rep[k] for k in ("missing", "crashed", "mismatched", "inconsistent")}
    lines = [
        "# Bulk collection report",
        "",
        f"Manifest `{jobs_path}`, records `{rollouts}`. Only json metadata and file sizes were read.",
        "",
        "## Coverage",
        "",
        f"- {rep['n_jobs']} manifest entries, {rep['n_records']} have a record (failed rollouts included).",
        f"- Manifest matches the split rules (`time_probe.manifest.jobs_for`): {rep['manifest_matches_split_rules']}.",
        f"- Missing records: {len(rep['missing'])}.",
        f"- Crashed (in `errors.jsonl` with no record): {len(rep['crashed'])}; "
        f"error-log entries in total: {rep['n_error_log_entries']}.",
        f"- Records whose metadata disagrees with their job: {len(rep['mismatched'])}.",
        f"- Records with task time present on failure or absent on success: {len(rep['inconsistent'])}.",
    ]
    for name, items in problems.items():
        if items:
            lines += ["", f"### {name}", ""] + [f"- `{json.dumps(i)}`" for i in items[:50]]
            if len(items) > 50:
                lines.append(f"- ... {len(items) - 50} more in bulk_summary.json")
    lines += ["", "## Success rate per set", ""] + _rate_table(rep["per_set"], "set")
    for s, groups in rep["per_task"].items():
        lines += ["", f"### {s}, per task", ""] + _rate_table(groups, "task")
    lines += [
        "",
        "## Storage",
        "",
        f"- {st['n_records']} records use {st['total_gb']:.1f} GB (json + npz; {st['total_bytes']:,} bytes).",
        f"- Mean per record: {st['bytes_per_record_mean'] / 1e6:.1f} MB "
        f"(npz {st['npz_bytes_min'] / 1e6:.1f}-{st['npz_bytes_max'] / 1e6:.1f} MB).",
        f"- The plan estimated about {st['estimate_gb']:g} GB; measured use is {st['ratio_to_estimate']:.1f}x that.",
        "",
    ]
    return "\n".join(lines)


def write_bulk_report(jobs_path: Path, rollout_dir: Path, out_dir: Path, estimate_gb: float = PLAN_ESTIMATE_GB) -> dict:
    """Summarise the records against the manifest at `jobs_path`; write <out>/bulk_summary.json and
    <out>/report.md. Returns the summary, with `ok` False if a job lacks a record or a record looks wrong."""
    jobs_path, rollout_dir, out_dir = Path(jobs_path), Path(rollout_dir), Path(out_dir)
    jobs = [json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
    rep = summarize(jobs, rollout_dir, estimate_gb)
    sets = list(dict.fromkeys(j["set"] for j in jobs))  # in manifest order
    expected = [j for s in sets for j in jobs_for(s)]
    rep["manifest_matches_split_rules"] = expected == jobs

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bulk_summary.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out_dir / "report.md").write_text(render(rep, jobs_path, rollout_dir))
    rep["ok"] = not any(rep[k] for k in ("missing", "mismatched", "inconsistent")) and rep["manifest_matches_split_rules"]
    return rep
