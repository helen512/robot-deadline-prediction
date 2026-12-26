"""Simulator geometry at each inference step, the input of the geometry baseline (plan: Evaluation).

Per inference step at control step t, from the record's `object_pose[t]` and `eef_pos[t]`:
the target's position (the first of `meta.objects_of_interest`, meta.target_object), the
basket's (the second; in libero_object always the basket), the gripper's, the reach distance
(gripper to target, 3-D) and the carry distance (target to basket in the table plane). At t = 0
these are the scene's metadata positions (`target_xy`, `basket_xy`, `eef_xyz_start`). An
object of interest that is a fixture (some libero_10 tasks: a stove, a cabinet) has no pose in
`object_pose`; its columns, and the distances that use it, are NaN.

`add_geometry` puts them in `Dataset.features[GEOMETRY]`, rows aligned with the dataset's
inference steps, so `Dataset.steps` hands them to predictors as `Steps.geometry`. They are cached
in their own file (`geometry.npz`), tagged with the rollout ids like the activation features.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .dataset import GEOMETRY, Dataset, Feature, _load_cached, _save_cached, load_dataset

COLUMNS = (
    "target_x", "target_y", "target_z",
    "basket_x", "basket_y", "basket_z",
    "gripper_x", "gripper_y", "gripper_z",
    "reach", "carry",
)


def record_geometry(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(infer_step, (K, len(COLUMNS)) float32) of one record."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        step = z["infer_step"]
        names = meta["object_names"]
        pose, eef = z["object_pose"][step], z["eef_pos"][step]
    t, b = (
        pose[:, names.index(n), :3] if n in names else np.full((len(step), 3), np.nan)
        for n in meta["objects_of_interest"][:2]
    )
    reach = np.linalg.norm(eef - t, axis=1, keepdims=True)
    carry = np.linalg.norm((t - b)[:, :2], axis=1, keepdims=True)
    return step, np.concatenate([t, b, eef, reach, carry], axis=1).astype(np.float32)


def load_with_geometry(root: Path | Dataset, feature: Feature, cache_dir: Path | None = None,
                       geometry_cache_dir: Path | None = None, workers: int = 1) -> Dataset:
    """The dataset in `root` with `feature` (cached in `cache_dir`) and the geometry (cached in
    `geometry_cache_dir`). A `Dataset` is returned as it is, with or without geometry."""
    if isinstance(root, Dataset):
        return root
    return add_geometry(load_dataset(root, (feature,), cache_dir, workers), root, geometry_cache_dir, workers)


def add_geometry(ds: Dataset, root: Path, cache_dir: Path | None = None, workers: int = 1) -> Dataset:
    """Add the geometry of every inference step of `ds` (loaded from `root`) to `ds.features`."""
    ids = ds.rollouts["rollout_id"].to_numpy(str)
    cache = None if cache_dir is None else Path(cache_dir) / f"{GEOMETRY}.npz"
    cached = None if cache is None else _load_cached(cache, ids)
    if cached is not None:
        G = cached["X"]
    else:
        paths = [str(Path(root) / f"{rid}.npz") for rid in ids]
        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                parts = list(ex.map(record_geometry, paths, chunksize=8))
        else:
            parts = [record_geometry(p) for p in paths]
        if not np.array_equal(np.concatenate([p[0] for p in parts]), ds.step_t):
            raise ValueError(f"inference steps in {root} do not match the dataset's")
        G = np.concatenate([p[1] for p in parts])
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            _save_cached(cache, ids, X=G)
    ds.features[GEOMETRY] = G
    return ds
