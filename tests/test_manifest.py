"""Manifests for every collection set follow the plan's data-collection table (issue #3)."""

from __future__ import annotations

import json

import pytest

from time_probe.manifest import ALL_SETS, jobs_for, split_of

# Counts from the plan's data-collection table (plandoc/2026-11-14-time-probe-plan.md).
PLAN_COUNTS = {"seen": 1400, "unseen": 300, "seeds": 800, "tier3": 400, "chunking": 630, "multisuite": 900,
               "deadline_pilot": 120, "deadline_pilot_15cm": 40,
               "perturbed_suites": 1040}


@pytest.mark.parametrize("set_name", sorted(PLAN_COUNTS))
def test_set_has_plan_count(set_name):
    assert len(jobs_for(set_name)) == PLAN_COUNTS[set_name]


def test_every_set_has_a_plan_count():
    assert set(ALL_SETS) == set(PLAN_COUNTS)


@pytest.mark.parametrize("set_name", ALL_SETS)
def test_manifest_is_deterministic(set_name):
    first = json.dumps(jobs_for(set_name))
    second = json.dumps(jobs_for(set_name))
    assert first == second


# The pilot's rollouts at the chosen radii are rollouts of perturbed_suites (same ids, same jobs).
PILOT_SETS = ("deadline_pilot", "deadline_pilot_15cm")


def test_rollout_ids_are_unique_across_all_sets():
    ids = [j["rollout_id"] for s in ALL_SETS if s not in PILOT_SETS for j in jobs_for(s)]
    assert len(ids) == len(set(ids)) == sum(n for s, n in PLAN_COUNTS.items() if s not in PILOT_SETS)
    pilot = [j["rollout_id"] for s in PILOT_SETS for j in jobs_for(s)]
    assert len(pilot) == len(set(pilot))


def test_pilot_rollouts_at_the_chosen_radius_are_the_same_jobs_as_the_main_set():
    main = {j["rollout_id"]: j for j in jobs_for("perturbed_suites")}
    reused = [j for s in PILOT_SETS for j in jobs_for(s) if j["rollout_id"] in main]
    assert len(reused) == 60  # 2 tasks x 10 scenes x 3 suites
    for j in reused:
        m = main[j["rollout_id"]]
        assert {k: v for k, v in j.items() if k != "set"} == {k: v for k, v in m.items() if k != "set"}


def test_bulk_sets_total_2900():
    assert sum(len(jobs_for(s)) for s in ("seen", "unseen", "seeds", "tier3")) == 2900


def test_rollout_id_format():
    assert jobs_for("seen")[0]["rollout_id"] == "libero_object_t0_s0000_n0_h10"
    assert jobs_for("tier3")[0]["rollout_id"] == "libero_spatial_t0_stock00_n0_h10"
    assert "libero_10_t9_stock19_n0_h10" in {j["rollout_id"] for j in jobs_for("tier3")}


def _scenes_by_split(set_name):
    out: dict[str, set] = {}
    for j in jobs_for(set_name):
        out.setdefault(j["split"], set()).add((j["suite"], j["task_id"], j["scene_id"]))
    return out


def test_seen_split_sizes():
    by_split = _scenes_by_split("seen")
    assert {k: len(v) for k, v in by_split.items()} == {"fit": 7 * 128, "val": 7 * 32, "tier1": 7 * 40}


def test_splits_never_share_a_scene():
    by_split: dict[str, set] = {}
    for s in ALL_SETS:
        for split, scenes in _scenes_by_split(s).items():
            by_split.setdefault(split, set()).update(scenes)
    names = sorted(by_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not (by_split[a] & by_split[b]), f"{a} and {b} share scenes"


def test_split_label_matches_split_of_scene_number():
    for s in ALL_SETS:
        for j in jobs_for(s):
            assert j["split"] == split_of(j["suite"], j["task_id"], j["scene_id"], j["perturb"])


@pytest.mark.parametrize(
    "task_id, scene_id, expected",
    [(0, 0, "fit"), (0, 127, "fit"), (3, 128, "val"), (6, 159, "val"), (6, 160, "tier1"), (6, 199, "tier1"),
     (7, 0, "tier2"), (9, 99, "tier2")],
)
def test_split_of_boundaries(task_id, scene_id, expected):
    assert split_of("libero_object", task_id, scene_id) == expected


def test_split_of_rejects_scene_outside_seen_range():
    with pytest.raises(ValueError):
        split_of("libero_object", 0, 200)


def test_extra_seed_scenes_are_tier1_or_tier2_scenes():
    seeds = jobs_for("seeds")
    assert {j["noise_seed"] for j in seeds} == {1, 2, 3, 4}
    main_scene_split = {
        (j["task_id"], j["scene_id"]): j["split"] for s in ("seen", "unseen") for j in jobs_for(s)
    }
    for j in seeds:
        key = (j["task_id"], j["scene_id"])
        assert main_scene_split[key] in ("tier1", "tier2")
        assert j["split"] == main_scene_split[key]
    per_task = {}
    for j in seeds:
        per_task.setdefault(j["task_id"], set()).add(j["scene_id"])
    assert sorted(per_task) == list(range(10))
    assert all(len(v) == 20 for v in per_task.values())


def test_only_seed_set_uses_extra_noise_seeds():
    for s in ALL_SETS:
        if s != "seeds":
            assert {j["noise_seed"] for j in jobs_for(s)} == {0}


def test_horizons():
    for s in ("seen", "unseen", "seeds", "tier3"):
        assert {j["execution_horizon"] for j in jobs_for(s)} == {10}
    chunk = jobs_for("chunking")
    assert {j["execution_horizon"] for j in chunk} == {5, 25, 50}
    assert {j["split"] for j in chunk} == {"tier1"}
