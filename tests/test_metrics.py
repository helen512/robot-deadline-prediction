"""Metrics, scene-resampling confidence intervals, the noise floor and the success claim."""

import numpy as np
import pytest

from time_probe.analysis.dataset import read_rollouts
from time_probe.analysis.metrics import noise_floor
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset


def test_noise_floor_matches_planted_seed_noise(tmp_path):
    # Seed noise 6 steps; the per-scene noise (10 steps) is shared by all seeds of a scene, so it
    # must not count toward the floor.
    spec = SyntheticSpec(scenes=range(160, 200), extra_seed_scenes=range(160, 200), seed_noise=6.0,
                         scene_noise=10.0, width=4, seed=3)
    write_synthetic_dataset(tmp_path, spec)
    floor = noise_floor(read_rollouts(tmp_path), split="tier1")

    assert floor["sd"] == pytest.approx(6.0, abs=0.6)
    # The best t = 0 predictor knows the scene's mean; its MAE is sd * sqrt(2 / pi) for Gaussian noise.
    assert floor["mae_t0"]["value"] == pytest.approx(6.0 * np.sqrt(2 / np.pi), abs=0.5)
    lo, hi = floor["mae_t0"]["ci"]
    assert lo < floor["mae_t0"]["value"] < hi
    assert floor["n_scenes"] > 100  # 3 tasks x 40 scenes, minus scenes with fewer than two successes
