# Can a robot predict a missed deadline before it moves?

On new scenes of familiar tasks, a probe combining success and timing caught **119 of 145 missed deadlines** before the first action. A timing-only probe caught 44. On unfamiliar tasks, the combined probe caught just 84 of 189 misses.

![Two LIBERO runs with an 8.4-second deadline. The on-time run starts at 86% and the late run at 19%.](comparison.png)

These two examples show how confidence changed every half second. Both robots finished the task. Only the first beat the 8.4-second deadline. The graph ends at completion or 7.5 seconds, whichever comes first.

**Mingyue Deng** · University of Waterloo ECE 780 team project with Thomas Badros and Lakshya Rao. I collected LIBERO rollouts, extracted frozen π₀.₅ policy activations, trained probes and evaluated missed deadlines.

## Replay the saved predictions

With Python and NumPy installed, run this from the repository root.

```sh
python demo.py
```

The [demo](demo.py) loads [saved predictions](results/deadline/predictions.npz), checks the counts below and prints the probability trace for runs 390 and 375. It needs no simulator, model download or GPU.

| Before movement | Runs | Misses | Combined recall | Timing-only recall | Combined accuracy |
|---|---:|---:|---:|---:|---:|
| Familiar tasks, new scenes | 280 | 145 | 82.1% | 30.3% | 77.5% |
| Unseen tasks | 300 | 189 | 44.4% | 8.5% | 61.7% |

A miss means failure or completion after step 168 at 20 Hz. The probe flags a miss below 50% probability of timely completion. Recall counts the fraction of actual misses flagged. Accuracy counts correct decisions across all runs.

## Why the baseline misses failures

The timing probe learns how long successful runs take. The paper reports 554 successful training rollouts. The [two-part model](time_probe/analysis/deadline.py) also estimates success from all 896 training runs, failures included. It multiplies that probability by the chance of finishing on time given success. On unseen tasks, even this model misses more than half of the deadline violations.

[Collection, splits and probe fitting](EXPERIMENT.md)
