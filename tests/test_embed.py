"""`python -m time_probe.analysis embed`: the layer-0 input (`embed`) step (issue #18), end to end
through the command on synthetic records. The records directory it reads holds only the summaries
of the rollouts outside the layer-0 set (their `.npz` deleted), as the bulk data does before the
backfill fills just the layer-0 set."""

import json
import shutil
import subprocess
import sys

import pytest

from time_probe.analysis.dataset import read_rollouts
from time_probe.analysis.selection import layer0_rollouts
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SEED = 8
# The planted signal is in the layer-0 input under the wrist pooling (synthetic records' embed is
# their VLM layer 0), so the pooling chosen on validation should be wrist.
PLANTED = dict(signal_layer=0, signal_pool="wrist", seed=SEED)
CHOSEN = {"features": [{"source": "vlm", "layer": 5, "pool": "wrist"}, {"source": "vlm", "layer": 11, "pool": "wrist"}],
          "name": "vlm_L05+L11_wrist"}
N_BOOT = 50
OUTPUTS = ["pooling.json", "pooling.md", "tier1_table.json", "tier1_table.md", "tier2_table.json", "tier2_table.md",
           "distribution.json", "distribution.md"]


def _write_bulk(root, **override):
    """Seen tasks 0-2 over every split (extra noise seeds on tier-1 scenes), unseen tasks 7-8
    (extra noise seeds), and tier-3 stock scenes, with failures, in one folder."""
    spec = {**PLANTED, **override}
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 2), extra_seed_scenes=range(160, 170), **spec))
    write_synthetic_dataset(root, SyntheticSpec(tasks=(7, 8), scenes=range(40), extra_seed_scenes=range(5), **spec))
    write_synthetic_dataset(root, SyntheticSpec(suite="libero_spatial", perturb=False, tasks=(0,), scenes=range(10),
                                                fail_rate=0.0, **spec))


def _layer0_only(full, dst):
    """A copy of `full` in which only the layer-0 set keeps its `.npz`; every summary is kept."""
    dst.mkdir(parents=True)
    rollouts = read_rollouts(full)
    keep = set(rollouts["rollout_id"][layer0_rollouts(rollouts)])
    for p in full.glob("*.json"):
        shutil.copy(p, dst / p.name)
        if p.stem in keep:
            shutil.copy(full / f"{p.stem}.npz", dst / f"{p.stem}.npz")
    return dst


def _run(command, *args):
    proc = subprocess.run([sys.executable, "-m", "time_probe.analysis", command, *map(str, args)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    base = tmp_path_factory.mktemp("embed")
    _write_bulk(base / "full")
    _layer0_only(base / "full", base / "rollouts")
    (base / "chosen.json").write_text(json.dumps(CHOSEN))
    return base


def _embed(data, rollouts, out, cache):
    return _run("embed", rollouts, "--out", out, "--cache", cache, "--feature-from", data / "chosen.json",
                "--n-boot", N_BOOT, "--workers", 1)


@pytest.fixture(scope="module")
def out(data):
    out = data / "results" / "embed"
    _embed(data, data / "rollouts", out, data / "cache")
    return out


def _read(out, name):
    return json.loads((out / f"{name}.json").read_text())


def test_one_command_writes_every_output(out):
    missing = [f for f in OUTPUTS if not (out / f).exists() or (out / f).stat().st_size == 0]
    assert missing == []


def test_pooling_is_chosen_on_validation_among_the_four_poolings_of_the_layer0_input(out):
    pooling = _read(out, "pooling")
    candidates = {c["features"][0]["pool"]: c for c in pooling["candidates"]}
    assert set(candidates) == {"global", "agentview", "wrist", "text"}
    assert all(c["features"][0] == {"source": "embed", "layer": 0, "pool": p} for p, c in candidates.items())
    assert pooling["chosen"]["features"] == [{"source": "embed", "layer": 0, "pool": "wrist"}]  # the planted pooling
    assert pooling["chosen"]["val_mae"] == min(c["val_mae"] for c in candidates.values())
    assert all("val_mae_t0" in c for c in candidates.values())
    assert pooling["compared"]["name"] == CHOSEN["name"]
    assert pooling["compared"]["val_mae"] > pooling["chosen"]["val_mae"]


@pytest.fixture(scope="module")
def existing(data):
    """The existing tier-1, transfer and distribution steps on the full records (every `.npz`), with
    the chosen VLM feature: what the chosen-feature rows and the all-record numbers must equal."""
    out = data / "existing"
    for step, sub in (("table", "tier1"), ("transfer", "transfer"), ("distribution", "distribution")):
        _run(step, data / "full", "--out", out / sub, "--cache", data / "full_cache",
             "--feature-from", data / "chosen.json", "--n-boot", N_BOOT, "--workers", 1)
    return out


CHOSEN_FEATURE = {"source": "vlm", "layer": "5+11", "pool": "wrist"}
LAYER0_PREDICTORS = {"point_probe", "point_probe_l2", "task_mean", "task_median", "elapsed_time", "elapsed_time_median",
                     "geometry", "shuffled_label", "shuffled_label_single"}


def _metric(ev, name, metric="mae_t0"):
    return ev["metrics"][name][metric]["value"]


def test_tier1_table_scores_the_layer0_predictors_and_the_chosen_vlm_probe_with_a_paired_difference(out):
    table = _read(out, "tier1_table")
    assert table["feature"] == {"source": "embed", "layer": 0, "pool": "wrist"}
    assert {k: table["compared_feature"][k] for k in ("source", "layer", "pool")} == CHOSEN_FEATURE
    ev = table["evaluation"]
    assert set(ev["metrics"]) == LAYER0_PREDICTORS | {"point_probe_compared"}
    paired = ev["paired"]["point_probe minus point_probe_compared"]
    for m in ("mae_t0", "mae_rollout", "r2_within_t0", "spearman_t0"):
        expected = _metric(ev, "point_probe", m) - _metric(ev, "point_probe_compared", m)
        assert paired[m]["value"] == pytest.approx(expected)
        lo, hi = paired[m]["ci"]
        assert lo <= paired[m]["value"] <= hi
    # The planted signal is in the layer-0 input only.
    assert paired["mae_t0"]["ci"][1] < 0
    assert table["success_claim"]["probe"] == "point_probe"
    md = (out / "tier1_table.md").read_text()
    assert "point_probe minus point_probe_compared (paired)" in md and "embed layer 0, wrist pooling" in md


def test_tier2_scores_the_tier1_predictors_with_no_retraining_and_the_same_paired_difference(out, existing):
    tier1, tier2 = _read(out, "tier1_table"), _read(out, "tier2_table")
    assert tier2["tier"] == "tier2"
    assert tier2["feature"] == tier1["feature"]
    assert tier2["fitted"] == tier1["fitted"]  # the same fits, penalties and all
    assert set(tier2["groups"]) == {"all"}
    ev = tier2["groups"]["all"]["evaluation"]
    assert set(ev["metrics"]) == LAYER0_PREDICTORS | {"point_probe_compared"}
    paired = ev["paired"]["point_probe minus point_probe_compared"]
    expected = _metric(ev, "point_probe") - _metric(ev, "point_probe_compared")
    assert paired["mae_t0"]["value"] == pytest.approx(expected)
    reference = json.loads((existing / "transfer" / "tier2_table.json").read_text())
    assert tier2["noise_floor"] is not None
    assert tier2["noise_floor"] == reference["noise_floor"]
    assert "point_probe minus point_probe_compared (paired)" in (out / "tier2_table.md").read_text()


DISTRIBUTION_PROBES = {"softmax_probe", "quantile_probe"}


def test_distribution_probes_are_scored_on_tiers_1_and_2_with_paired_layer0_minus_chosen_differences(out):
    dist = _read(out, "distribution")
    assert dist["feature"] == {"source": "embed", "layer": 0, "pool": "wrist"}
    assert {k: dist["compared_feature"][k] for k in ("source", "layer", "pool")} == CHOSEN_FEATURE
    assert set(dist["tiers"]) == {"tier1", "tier2"}
    # The records also hold extra-noise-seed and tier-3 rollouts, which are not in the layer-0 set.
    assert set(dist["sets_not_scored"]) == {"tier1_noise_seeds", "tier2_noise_seeds", "tier3_libero_spatial"}
    for tier, s in dist["tiers"].items():
        assert set(s["metrics"]) == DISTRIBUTION_PROBES | {f"{p}_compared" for p in DISTRIBUTION_PROBES}
        assert set(s["difference"]) == {"softmax_probe"}  # softmax minus quantile, as in the existing step
        for p in DISTRIBUTION_PROBES:
            paired = s["paired"][f"{p} minus {p}_compared"]
            for m in ("crps_t0", "nll_t0", "crps_rollout", "nll_rollout", "coverage_0.8_t0"):
                expected = s["metrics"][p][m]["value"] - s["metrics"][f"{p}_compared"][m]["value"]
                assert paired[m]["value"] == pytest.approx(expected), (tier, p, m)
    assert dist["tiers"]["tier1"]["paired"]["softmax_probe minus softmax_probe_compared"]["crps_t0"]["ci"][1] < 0
    md = (out / "distribution.md").read_text()
    assert "softmax_probe minus softmax_probe_compared" in md and "tier1_noise_seeds" in md


def test_success_rates_and_noise_floor_are_those_of_every_record(out, existing):
    """Only the layer-0 set's records are loaded, but failures and extra noise seeds still count."""
    tier1 = _read(out, "tier1_table")
    reference = json.loads((existing / "tier1" / "tier1_table.json").read_text())
    assert tier1["noise_floor"] is not None
    assert tier1["noise_floor"] == reference["noise_floor"]
    assert tier1["success_rates"] == reference["success_rates"]
    assert set(tier1["success_rates"]) == {"fit", "val", "tier1", "tier2", "tier3"}


def _same_entries(a: dict, b: dict):
    """Every metric's value and interval equal, between two {metric: {"value", "ci"}} dicts."""
    assert set(a) == set(b)
    for m in a:
        assert a[m]["value"] == pytest.approx(b[m]["value"], rel=1e-9, abs=1e-12, nan_ok=True), m
        assert a[m]["ci"] == pytest.approx(b[m]["ci"], rel=1e-9, abs=1e-12, nan_ok=True), m


def test_chosen_feature_rows_equal_the_existing_steps_on_every_record(out, existing):
    """The restricted loading changes nothing for the chosen VLM feature: its rows here are the
    point probe of the existing tier-1 and tier-2 tables and the existing distribution probes."""
    tier1 = _read(out, "tier1_table")
    ref1 = json.loads((existing / "tier1" / "tier1_table.json").read_text())
    _same_entries(tier1["evaluation"]["metrics"]["point_probe_compared"], ref1["evaluation"]["metrics"]["point_probe"])
    _same_entries(tier1["evaluation"]["difference"]["point_probe_compared"],
                  ref1["evaluation"]["difference"]["point_probe"])
    assert tier1["fitted"]["point_probe_compared"] == ref1["fitted"]["point_probe"]

    tier2 = _read(out, "tier2_table")["groups"]["all"]["evaluation"]
    ref2 = json.loads((existing / "transfer" / "tier2_table.json").read_text())["groups"]["all"]["evaluation"]
    _same_entries(tier2["metrics"]["point_probe_compared"], ref2["metrics"]["point_probe"])

    dist = _read(out, "distribution")
    ref = json.loads((existing / "distribution" / "distribution.json").read_text())
    for tier in ("tier1", "tier2"):
        for p in DISTRIBUTION_PROBES:
            _same_entries(dist["tiers"][tier]["metrics"][f"{p}_compared"], ref["tiers"][tier]["metrics"][p])
    assert dist["probes"]["softmax_probe_compared"] == ref["probes"]["softmax_probe"]


def test_records_outside_the_layer0_set_are_never_opened(data, out):
    """The step ran on a folder where only the layer-0 set has its `.npz`."""
    rollouts = read_rollouts(data / "rollouts")
    outside = rollouts["rollout_id"][~layer0_rollouts(rollouts)]
    assert len(outside) > 0
    assert not any((data / "rollouts" / f"{rid}.npz").exists() for rid in outside)
    assert _read(out, "pooling")["layer0_set"]["n_rollouts"] == len(rollouts) - len(outside)


@pytest.fixture(scope="module")
def tests_changed(data, existing):
    """The layer-0 folder with every tier-1 and tier-2 record replaced by one whose signal is
    planted under another pooling (same metadata: the same seed draws the same task times), run
    with the whole-dataset cache the existing steps wrote as --cache."""
    changed_full = data / "changed_full"
    _write_bulk(changed_full, signal_pool="global")
    changed = data / "changed"
    shutil.copytree(data / "rollouts", changed)
    rollouts = read_rollouts(changed)
    for rid in rollouts["rollout_id"][rollouts["split"].isin(["tier1", "tier2"]).to_numpy()]:
        assert (changed_full / f"{rid}.json").read_text() == (changed / f"{rid}.json").read_text()
        if (changed / f"{rid}.npz").exists():
            shutil.copy(changed_full / f"{rid}.npz", changed / f"{rid}.npz")
    cache = data / "full_cache"
    before = {p.name: p.read_bytes() for p in cache.iterdir() if p.is_file()}
    out = data / "changed_results"
    _embed(data, changed, out, cache)
    return out, cache, before


def test_pooling_is_chosen_from_validation_alone(out, tests_changed):
    changed, _, _ = tests_changed
    assert _read(changed, "pooling")["candidates"] == _read(out, "pooling")["candidates"]
    assert _read(changed, "pooling")["chosen"] == _read(out, "pooling")["chosen"]
    # The change reached the tables: the wrist-pooled probe no longer finds the signal on tier 1.
    mae = [_metric(_read(o, "tier1_table")["evaluation"], "point_probe") for o in (out, changed)]
    assert mae[1] > mae[0]


def test_layer0_set_is_cached_apart_from_the_whole_dataset_cache(tests_changed):
    _, cache, before = tests_changed
    assert before  # the existing steps wrote a whole-dataset cache there
    assert {p.name: p.read_bytes() for p in cache.iterdir() if p.is_file()} == before
    assert (cache / "layer0" / "index.npz").exists() and (cache / "layer0" / "geometry.npz").exists()
