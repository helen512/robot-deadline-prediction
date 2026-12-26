"""`python -m time_probe.analysis all`: every table and figure of the results report from the stored
rollout records, in one command, with one feature spec (end to end on a synthetic data directory laid
out like data/: bulk records and their manifest, chunking rollouts at horizons 5, 25 and 50, two
pilots, and a stored latency measurement)."""

import json
import subprocess
import sys

import pytest

from time_probe.analysis.dataset import DEFAULT_FEATURE, describe_feature
from time_probe.analysis.selection import read_chosen
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.manifest import CHUNK_HORIZONS, CHUNK_SCENES

SEED = 6
# The planted signal sits away from the default feature (layer 9, global), so a step that ignored
# the chosen spec would show up as a different feature in its result file.
SIGNAL = dict(signal_layer=13, signal_pool="wrist", seed=SEED)

# The layer-0 step (`embed`, results/embed/) is not part of `all`; its outputs are test_embed.OUTPUTS.
OUTPUTS = [
    "bulk/report.md", "bulk/bulk_summary.json",
    "selection/sweep.csv", "selection/selection.json", "selection/chosen.json",
    "selection/geometry_baseline.json", "selection/geometry_baseline.md",
    "spread/spread.json", "spread/spread.md",
    "tier1/tier1_table.json", "tier1/tier1_table.md",
    "distribution/distribution.json", "distribution/distribution.md",
    "transfer/tier2_table.json", "transfer/tier2_table.md", "transfer/tier3_table.json", "transfer/tier3_table.md",
    "curve/curve.json", "curve/curve.md", "curve/curve.png",
    "chunking/chunking.json", "chunking/chunking.md", "chunking/chunking.png",
    *(f"{p}/{f}" for p in ("pilot", "pilot_v2")
      for f in ("pilot_summary.json", "report.md", "target_position_vs_task_time.png")),
]
FEATURE_FILES = ["tier1/tier1_table.json", "distribution/distribution.json", "transfer/tier2_table.json",
                 "transfer/tier3_table.json", "curve/curve.json", "chunking/chunking.json"]
LATENCY_MS = 123.0


def _set_of(meta):
    if meta["suite"] != "libero_object":
        return "tier3"
    if meta["noise_seed"] != 0:
        return "seeds"
    return "seen" if meta["task_id"] < 7 else "unseen"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A data/-like layout: <tmp>/bulk/rollouts (seen tasks 0-2, unseen tasks 7-8 with extra noise
    seeds, stock scenes of libero_spatial and libero_10), <tmp>/bulk/jobs.jsonl listing every record,
    <tmp>/chunking/rollouts (the seen tasks' chunking scenes at horizons 5, 25 and 50) and two pilots,
    <tmp>/pilot/rollouts and <tmp>/pilot_v2/rollouts."""
    base = tmp_path_factory.mktemp("pipeline")
    root = base / "bulk" / "rollouts"
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 2), extra_seed_scenes=range(160, 170), **SIGNAL))
    write_synthetic_dataset(root, SyntheticSpec(tasks=(7, 8), scenes=range(100), extra_seed_scenes=range(10), **SIGNAL))
    write_synthetic_dataset(root, SyntheticSpec(suite="libero_spatial", perturb=False, tasks=(0, 1), scenes=range(20),
                                                fail_rate=0.0, **SIGNAL))
    write_synthetic_dataset(root, SyntheticSpec(suite="libero_10", perturb=False, tasks=(0, 1), scenes=range(20),
                                                fail_rate=0.0, task_base={0: 240.0, 1: 260.0}, **SIGNAL))
    jobs = []
    for p in sorted(root.glob("*.json")):
        m = json.loads(p.read_text())
        jobs.append({k: m[k] for k in ("rollout_id", "suite", "task_id", "scene_id", "noise_seed", "execution_horizon")}
                    | {"set": _set_of(m)})
    (base / "bulk" / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    for h in CHUNK_HORIZONS:
        write_synthetic_dataset(base / "chunking" / "rollouts",
                                SyntheticSpec(tasks=(0, 1, 2), scenes=CHUNK_SCENES, horizon=h, **SIGNAL))
    for pilot in ("pilot", "pilot_v2"):
        write_synthetic_dataset(base / pilot / "rollouts",
                                SyntheticSpec(tasks=(0, 1), scenes=range(10), extra_seed_scenes=range(3), seed=SEED))
    return base


def _run(*args):
    return subprocess.run([sys.executable, "-m", "time_probe.analysis", "all", *map(str, args)],
                          capture_output=True, text=True)


def _with_latency(out):
    # The latency is measured on a GPU by scripts/latency.py; the pipeline reads it, as from results/latency/.
    (out / "latency").mkdir(parents=True)
    (out / "latency" / "latency.json").write_text(json.dumps({"latency_ms": LATENCY_MS}))
    return out


@pytest.fixture(scope="module")
def out(data):
    """The whole command with its defaults: selection, chunking and pilots found next to the bulk records."""
    out = _with_latency(data / "results")
    proc = _run(data / "bulk" / "rollouts", "--out", out, "--n-boot", 50, "--workers", 1,
                "--cache", data / "cache", "--chunk-cache", data / "chunk_cache")
    assert proc.returncode == 0, proc.stderr
    return out


def test_one_command_writes_every_table_and_figure(out):
    missing = [f for f in OUTPUTS if not (out / f).exists() or (out / f).stat().st_size == 0]
    assert missing == []


def test_the_layer0_step_is_not_part_of_all(out):
    assert not (out / "embed").exists()


def test_bulk_report_reads_the_manifest_next_to_the_rollouts(data, out):
    summary = json.loads((out / "bulk/bulk_summary.json").read_text())
    n_jobs = len((data / "bulk" / "jobs.jsonl").read_text().splitlines())
    assert summary["n_jobs"] == summary["n_records"] == n_jobs
    assert set(summary["per_set"]) == {"seen", "unseen", "seeds", "tier3"}


def test_every_result_uses_the_selected_feature_spec(out):
    chosen = describe_feature(read_chosen(out / "selection/chosen.json"))
    assert chosen != describe_feature(DEFAULT_FEATURE)  # the planted signal moved the choice
    for f in FEATURE_FILES:
        assert json.loads((out / f).read_text())["feature"] == chosen, f


def test_tables_use_the_geometry_baseline_chosen_on_validation(out):
    choice = json.loads((out / "selection/geometry_baseline.json").read_text())
    assert choice["chosen"] in ("t0", "all_steps")
    for f in ("tier1/tier1_table.json", "transfer/tier2_table.json", "transfer/tier3_table.json"):
        assert json.loads((out / f).read_text())["geometry_fit_on"] == choice["chosen"], f


def test_pilot_summaries_are_written_per_pilot_directory(data, out):
    for pilot in ("pilot", "pilot_v2"):
        summary = json.loads((out / pilot / "pilot_summary.json").read_text())
        assert summary["n_rollouts"] == len(list((data / pilot / "rollouts").glob("*.json")))


def test_chunking_uses_the_stored_latency(out):
    chunking = json.loads((out / "chunking/chunking.json").read_text())
    assert chunking["latency_ms"] == LATENCY_MS
    assert chunking["horizons"] == [5, 10, 25, 50]


def test_skip_select_reuses_the_stored_choice(data, out, tmp_path):
    """Selection is the slow step: `--skip-select` reads the chosen spec from `--feature-from`
    (default <out>/selection/chosen.json) instead."""
    planted = tmp_path / "chosen.json"
    planted.write_text(json.dumps({"features": [{"source": "vlm", "layer": 13, "pool": "wrist"}]}))
    fresh = tmp_path / "results"
    proc = _run(data / "bulk" / "rollouts", "--out", fresh, "--skip-select", "--feature-from", planted,
                "--skip-chunking", "--skip-pilots", "--n-boot", 50, "--workers", 1, "--cache", data / "cache")
    assert proc.returncode == 0, proc.stderr
    assert not (fresh / "selection").exists()
    assert not (fresh / "pilot").exists()
    expected = {"source": "vlm", "layer": 13, "pool": "wrist"}
    for f in FEATURE_FILES:
        if f.startswith("chunking/"):
            assert not (fresh / f).exists()
            continue
        assert json.loads((fresh / f).read_text())["feature"] == expected, f


def test_skip_select_without_a_stored_choice_stops_before_computing_anything(data, tmp_path):
    fresh = tmp_path / "results"
    proc = _run(data / "bulk" / "rollouts", "--out", fresh, "--skip-select", "--skip-chunking", "--workers", 1)
    assert proc.returncode != 0
    assert "chosen.json" in proc.stderr and "--skip-select" in proc.stderr
    assert not fresh.exists()


def test_chunking_without_a_stored_latency_stops_before_computing_anything(data, tmp_path):
    fresh = tmp_path / "results"
    proc = _run(data / "bulk" / "rollouts", "--out", fresh, "--workers", 1)  # chunking records found by default
    assert proc.returncode != 0
    assert "latency" in proc.stderr
    assert not fresh.exists()
