"""Load a rollout dataset (a directory of records, see `time_probe.rollout`) into probe inputs.

A `Dataset` holds one row per rollout (`rollouts`) and one row per inference step of every
rollout, failed ones included. Each requested `FeatureSpec` gives a (steps, width) matrix.

Records are large (about 17 MB, mostly images and activations), so the loader reads the
metadata from the json files and opens only the `infer_step` key and the activation keys the
features need. Extracted features can be cached per dataset: one file per feature plus an index
of the steps, each tagged with the rollout ids it was built from. A cache whose ids no longer
match the directory is rebuilt. All requested features missing from the cache are extracted in
one pass over the records.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..manifest import split_of
from ..policy import EXPERT_LAYERS, POOLS

N_VLM_LAYERS = 18


@dataclass(frozen=True)
class FeatureSpec:
    """One activation vector per inference step: a VLM layer (0-17) under one pooling, the
    initial tokens presented to Gemma (source "embed", layer 0, the input to VLM layer 0) under
    one pooling, or an
    action-expert layer (EXPERT_LAYERS) at the final denoising step with its 50 action tokens kept
    separate (pool "tokens", the tokens flattened in order)."""

    layer: int = 9
    pool: str = "global"
    source: str = "vlm"

    def __post_init__(self):
        if self.source == "vlm":
            if not 0 <= self.layer < N_VLM_LAYERS or self.pool not in POOLS:
                raise ValueError(f"no VLM feature at layer {self.layer}, pool {self.pool!r}")
        elif self.source == "embed":
            if self.layer != 0 or self.pool not in POOLS:
                raise ValueError(f"no embed feature at layer {self.layer}, pool {self.pool!r}")
        elif self.source == "expert":
            if self.layer not in EXPERT_LAYERS or self.pool != "tokens":
                raise ValueError(f"no expert feature at layer {self.layer}, pool {self.pool!r}")
        else:
            raise ValueError(f"unsupported feature source {self.source!r}")

    @property
    def key(self) -> str:
        """Its name (`feature_name`), which is also its cache file's stem."""
        return feature_name(self)

    def extract(self, arrays) -> np.ndarray:
        """(K, width) float16 from a record's arrays."""
        if self.source == "expert":
            a = arrays["expert"][:, EXPERT_LAYERS.index(self.layer)]
            return np.asarray(a.reshape(len(a), -1), dtype=np.float16)
        if self.source == "embed":
            return np.asarray(arrays["embed"][:, POOLS.index(self.pool)], dtype=np.float16)
        return np.asarray(arrays[self.source][:, self.layer, POOLS.index(self.pool)], dtype=np.float16)

    def to_json(self) -> dict:
        return {"source": self.source, "layer": self.layer, "pool": self.pool}


# A middle VLM layer under global pooling, until layer and pooling are selected on validation (#6).
DEFAULT_FEATURE = FeatureSpec(layer=9, pool="global")

# What a probe reads: one spec, or several whose columns are concatenated in order (the feature
# selection's chosen.json may pick a concatenation; see selection.read_chosen).
Feature = FeatureSpec | tuple[FeatureSpec, ...]


def as_specs(feature: Feature) -> tuple[FeatureSpec, ...]:
    return (feature,) if isinstance(feature, FeatureSpec) else tuple(feature)


def feature_name(feature: Feature) -> str:
    """vlm_L09_global; vlm_L05+L11+L17_wrist (specs of one source and pool); expert_L11_tokens.
    Specs of mixed sources or pools join their names with "+"."""
    specs = as_specs(feature)
    s = specs[0]
    if len({(x.source, x.pool) for x in specs}) == 1:
        return f"{s.source}_{'+'.join(f'L{x.layer:02d}' for x in specs)}_{s.pool}"
    return "+".join(feature_name(x) for x in specs)


def describe_feature(feature: Feature) -> dict:
    """For result files: source, layer and pool of one spec; for a concatenation, the same keys
    joined with "+" (e.g. layer "5+11+17") plus the list of specs under "features"."""
    specs = as_specs(feature)
    if len(specs) == 1:
        return specs[0].to_json()

    def join(vals):
        return "+".join(dict.fromkeys(str(v) for v in vals))

    return {
        "source": join(s.source for s in specs),
        "layer": join(s.layer for s in specs),
        "pool": join(s.pool for s in specs),
        "features": [s.to_json() for s in specs],
    }

# Key of the simulator geometry in Dataset.features (see geometry.py).
GEOMETRY = "geometry"

ROLLOUT_COLUMNS = ("rollout_id", "suite", "task_id", "scene_id", "perturb", "noise_seed", "execution_horizon", "success")


@dataclass
class Steps:
    """Inference steps of a set of rollouts, with their labels. Rows line up across fields."""

    X: np.ndarray  # (n, width) float32 unless asked otherwise
    rollout: np.ndarray  # (n,) row of the rollout in Dataset.rollouts
    task_id: np.ndarray
    scene_id: np.ndarray
    t: np.ndarray  # control steps elapsed at the inference step
    task_time: np.ndarray  # control steps; NaN for a failed rollout
    remaining: np.ndarray  # task_time - t; NaN for a failed rollout
    geometry: np.ndarray | None = None  # (n, len(geometry.COLUMNS)) if the dataset has it (geometry.add_geometry)

    def __len__(self) -> int:
        return len(self.t)

    def subset(self, mask: np.ndarray) -> "Steps":
        return Steps(**{k: None if v is None else v[mask] for k, v in self.__dict__.items()})

    def at_t0(self) -> "Steps":
        """The first inference step of each rollout."""
        return self.subset(self.t == 0)

    @property
    def scene_groups(self) -> np.ndarray:
        """A scene is (task, scene id): scene ids repeat across tasks."""
        return self.task_id.astype(np.int64) * 100_000 + self.scene_id


def task_keys(suite, task_id) -> np.ndarray:
    """"suite/task" per row: task ids restart at 0 in every suite."""
    return np.char.add(np.char.add(np.asarray(suite).astype(str), "/"), np.asarray(task_id).astype(str))


def scene_keys(suite, task_id, scene_id) -> np.ndarray:
    """"suite/task/scene" per row: scene ids repeat across tasks and suites."""
    return np.char.add(np.char.add(task_keys(suite, task_id), "/"), np.asarray(scene_id).astype(str))


@dataclass
class Dataset:
    rollouts: pd.DataFrame  # ROLLOUT_COLUMNS + task_time (NaN if failed) + split
    step_rollout: np.ndarray  # (N,) row in `rollouts` of each inference step
    step_t: np.ndarray  # (N,) control step of each inference step
    features: dict[str, np.ndarray]  # FeatureSpec.key -> (N, width) float16; GEOMETRY -> (N, 11) float32

    def steps(
        self, rollout_mask, feature: Feature = DEFAULT_FEATURE, dtype=np.float32
    ) -> Steps:
        """All inference steps of the rollouts selected by a boolean mask over `rollouts`. Several
        feature specs give their columns side by side, in order. Wide features (the action expert)
        can stay float16 with `dtype`."""
        specs = as_specs(feature)
        rows = np.flatnonzero(np.asarray(rollout_mask))
        sel = np.isin(self.step_rollout, rows)
        r = self.rollouts
        idx = self.step_rollout[sel]
        task_time = r["task_time"].to_numpy(float)[idx]
        t = self.step_t[sel].astype(float)
        return Steps(
            X=np.concatenate([self.features[s.key][sel] for s in specs], axis=1, dtype=dtype) if specs
            else np.zeros((int(sel.sum()), 0), dtype),
            rollout=idx,
            task_id=r["task_id"].to_numpy()[idx],
            scene_id=r["scene_id"].to_numpy()[idx],
            t=t,
            task_time=task_time,
            remaining=task_time - t,
            geometry=self.features[GEOMETRY][sel] if GEOMETRY in self.features else None,
        )


def read_rollouts(root: Path) -> pd.DataFrame:
    """One row per record in `root`, from the json metadata, with its split (manifest.split_of)."""
    metas = [json.loads(p.read_text()) for p in sorted(Path(root).glob("*.json"))]
    if not metas:
        raise FileNotFoundError(f"no rollout records in {root}")
    df = pd.DataFrame([{k: m[k] for k in ROLLOUT_COLUMNS} for m in metas])
    df["task_time"] = [np.nan if m["task_time_steps"] is None else float(m["task_time_steps"]) for m in metas]
    df["split"] = [split_of(m["suite"], m["task_id"], m["scene_id"], m["perturb"]) for m in metas]
    return df


def _read_record(path: str, specs: tuple[FeatureSpec, ...]) -> tuple[np.ndarray, list[np.ndarray]]:
    with np.load(path) as z:  # NpzFile decompresses a key only when it is accessed
        kept = json.loads(str(z["meta"])).get("kept_vlm_layers") if "meta" in z.files else None
        if kept is not None:
            missing = sorted({s.layer for s in specs if s.source == "vlm"} - set(kept))
            if missing:
                raise ValueError(f"{path} keeps only VLM layers {kept} (collect.py --keep-layers); "
                                 f"layers {missing} were zeroed")
        arrays = {s.source: z[s.source] for s in specs}
        return z["infer_step"], [s.extract(arrays) for s in specs]


def load_dataset(
    root: Path,
    features: tuple[Feature, ...] | list[Feature] = (DEFAULT_FEATURE,),
    cache_dir: Path | None = None,
    workers: int = 1,
    keep: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> Dataset:
    """`keep` (a boolean mask over `read_rollouts(root)`) restricts the dataset to some rollouts; the
    others' records are never opened. Give a restricted dataset its own cache directory: a cache
    holds one set of rollouts and is rebuilt for another."""
    root = Path(root)
    rollouts = read_rollouts(root)
    if keep is not None:
        rollouts = rollouts[np.asarray(keep(rollouts), dtype=bool)].reset_index(drop=True)
    ids = rollouts["rollout_id"].to_numpy(str)
    features = tuple(dict.fromkeys(s for f in features for s in as_specs(f)))

    cached: dict[str, np.ndarray] = {}
    index = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        index = _load_cached(cache_dir / "index.npz", ids)
        if index is not None:
            for s in features:
                f = _load_cached(cache_dir / f"{s.key}.npz", ids)
                if f is not None:
                    cached[s.key] = f["X"]
    missing = tuple(s for s in features if s.key not in cached)

    if missing or index is None:
        paths = [str(root / f"{rid}.npz") for rid in ids]
        if workers > 1:
            # spawn, not fork: the parent may already run torch threads.
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                parts = list(ex.map(_read_record, paths, [missing] * len(paths), chunksize=4))
        else:
            parts = [_read_record(p, missing) for p in paths]
        step_t = np.concatenate([p[0] for p in parts]).astype(np.int32)
        step_rollout = np.repeat(np.arange(len(parts)), [len(p[0]) for p in parts])
        for j, s in enumerate(missing):
            cached[s.key] = np.concatenate([p[1][j] for p in parts])
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            _save_cached(cache_dir / "index.npz", ids, step_t=step_t, step_rollout=step_rollout)
            for s in missing:
                _save_cached(cache_dir / f"{s.key}.npz", ids, X=cached[s.key])
    else:
        step_t, step_rollout = index["step_t"], index["step_rollout"]

    return Dataset(rollouts, step_rollout, step_t, {s.key: cached[s.key] for s in features})


def _load_cached(path: Path, ids: np.ndarray) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        if not np.array_equal(z["rollout_ids"], ids):
            return None
        return {k: z[k] for k in z.files if k != "rollout_ids"}


def _save_cached(path: Path, ids: np.ndarray, **arrays) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez(tmp, rollout_ids=ids, **arrays)
    tmp.replace(path)
