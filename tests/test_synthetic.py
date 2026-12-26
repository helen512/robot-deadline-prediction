"""The synthetic dataset generator writes records in the rollout record format (time_probe.rollout)."""

import json

import numpy as np

from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

ARRAY_KEYS = {
    "sim_state", "object_pose", "eef_pos", "gripper_qpos", "action", "success", "infer_step",
    "images", "state", "vlm", "embed", "expert", "chunk", "infer_ms",
}


def test_writes_valid_rollout_records(tmp_path):
    write_synthetic_dataset(tmp_path, SyntheticSpec(tasks=(0,), scenes=range(160, 164), seed=0))

    jsons = sorted(tmp_path.glob("*.json"))
    assert [p.stem for p in jsons] == [f"libero_object_t0_s{s:04d}_n0_h10" for s in range(160, 164)]
    for p in jsons:
        meta = json.loads(p.read_text())
        with np.load(p.with_suffix(".npz")) as z:
            assert ARRAY_KEYS | {"meta"} == set(z.files)
            assert json.loads(str(z["meta"])) == meta
            T, K = len(z["action"]), len(z["infer_step"])
            assert z["vlm"].shape[:3] == (K, 18, 4) and z["vlm"].dtype == np.float16
            assert z["embed"].shape[:2] == (K, 4) and z["embed"].dtype == np.float16
            assert z["expert"].shape[:3] == (K, 3, 50) and z["expert"].dtype == np.float16
            assert z["infer_step"][0] == 0 and np.all(np.diff(z["infer_step"]) == 10)
            assert z["sim_state"].shape[0] == T + 1 and z["success"].shape == (T,)
            assert meta["inference_calls"] == K and meta["control_steps"] == T
            if meta["success"]:
                assert meta["task_time_steps"] == T and z["success"][-1] and not z["success"][:-1].any()
            else:
                assert meta["task_time_steps"] is None and T == meta["max_steps"] and not z["success"].any()
