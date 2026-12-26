# From scenes to deadline estimates

The [manifest](time_probe/manifest.py) fixes the split before simulation. For LIBERO Object tasks 0–6, scene IDs 0–127 train the model, 128–159 select features and 160–199 test generalization to new scenes. Tasks 7–9 contribute 100 held-out scenes each. Keep additional noise seeds and alternative action horizons separate.

The [recorder](time_probe/policy.py) captures layer outputs from the frozen lerobot/pi05_libero_finetuned_v044 policy. The [selected feature](results/selection/chosen.json) averages fixed-camera tokens at VLM layer 10.

## Full experiment

Use a Linux GPU environment with LeRobot, LIBERO, the policy weights, PyTorch, NumPy, pandas, SciPy, scikit-learn and Matplotlib. Point LIBERO_WS at the external Pixi workspace with LIBERO configured. The simulation environment, model weights and raw rollouts are separate from this snapshot. These commands describe the original workflow. Only the saved-prediction demo was tested for this release.

```sh
python scripts/make_jobs.py --out data/bulk
bash scripts/libero_python.sh scripts/collect.py --jobs data/bulk/jobs.jsonl --out data/bulk/rollouts
python -m time_probe.analysis.deadline data/bulk/rollouts --out results/deadline --feature-from results/selection/chosen.json
python -m time_probe.analysis.deadline_predictions data/bulk/rollouts --out results/deadline/predictions.npz --feature-from results/selection/chosen.json
```

The reported 554 is from the course paper. The aggregate predictions in this snapshot support evaluation, not a recount of successful training trajectories.
