"""Does a non-linear head beat the linear one? The cure probe with an MLP success head, against the
cure probe with the linear success head (survival.py), on the deadline task (deadline.py).

Only the success head changes: P(success | activations at t) comes from a one-hidden-layer MLP on the
same inputs (standardized features plus one indicator per 10-step bin of elapsed time). P(remaining
<= x | success) is the same linear softmax probe in both, fitted once. So any difference is the effect
of the non-linearity on predicting failure.

The MLP: inputs -> Linear(hidden) -> ReLU -> Dropout -> Linear(1), binary cross-entropy, AdamW, full
batch. Weight decay and the number of epochs are chosen by 5-fold cross-validation grouped by scene
on the fit split (held-out cross-entropy), as the linear heads choose their penalty. Both probes are
fitted on the libero_object fit split, failed rollouts included, and scored on tiers 1 and 2 with
deadline_metrics; paired differences (MLP minus linear) resample rollouts within task.

  python -m time_probe.analysis.deadline_mlp data/bulk/rollouts --out results/deadline_mlp \\
      --cache data/cache/features/bulk --feature-from results/selection/chosen.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import Steps, load_dataset
from .deadline import CV_PENALTY, SCORED, bootstrap_scores
from .distribution import N_BINS, SoftmaxBinProbe
from .probes import scene_folds, standardizer
from .selection import read_chosen
from .splits import in_split
from .survival import BIN_WIDTH, CureProbe, deadline_labels, deadline_metrics

DEADLINES = (168, 180)
TIMES = (0, 50, 100)
WEIGHT_DECAYS = (1e-3, 1e-2, 1e-1)
EPOCHS = (100, 200, 400)
HIDDEN = 256
DROPOUT = 0.3
LR = 1e-3
TIERS = ("tier1", "tier2")


class MLPSuccessHead:
    """P(the rollout succeeds | features and elapsed-time bin at t), one hidden layer."""

    def __init__(self, hidden: int = HIDDEN, dropout: float = DROPOUT, weight_decays=WEIGHT_DECAYS,
                 epochs=EPOCHS, n_folds: int = 5, seed: int = 0, n_time_bins: int = N_BINS):
        self.hidden, self.dropout = hidden, dropout
        self.weight_decays, self.epochs = tuple(weight_decays), tuple(sorted(epochs))
        self.n_folds, self.seed, self.n_time_bins = n_folds, seed, n_time_bins
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _inputs(self, steps: Steps) -> np.ndarray:
        a0 = np.clip(np.floor(steps.t / BIN_WIDTH).astype(int), 0, self.n_time_bins - 1)
        return np.concatenate([steps.X, np.eye(self.n_time_bins, dtype=steps.X.dtype)[a0]], 1)

    def _net(self, d: int) -> torch.nn.Module:
        return torch.nn.Sequential(torch.nn.Linear(d, self.hidden), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
                                   torch.nn.Linear(self.hidden, 1)).to(self.device)

    def _train(self, Z, y, weight_decay: float, epochs, Zv=None, yv=None):
        """Train for max(epochs); with held-out rows, return the held-out loss after each count in `epochs`."""
        torch.manual_seed(self.seed)
        net = self._net(Z.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=weight_decay)
        pos = float(y.mean())
        with torch.no_grad():  # start at the base rate
            net[-1].bias.fill_(np.log(pos / (1 - pos)))
        losses, marks = {}, set(epochs)
        for e in range(1, max(epochs) + 1):
            net.train()
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net(Z)[:, 0], y).backward()
            opt.step()
            if Zv is not None and e in marks:
                net.eval()
                with torch.no_grad():
                    losses[e] = float(F.binary_cross_entropy_with_logits(net(Zv)[:, 0], yv))
        return net, losses

    def fit(self, steps: Steps) -> "MLPSuccessHead":
        X = torch.as_tensor(self._inputs(steps), dtype=torch.float32)
        self.mu, self.sd = standardizer(X)
        Z = ((X - self.mu) / self.sd).to(self.device)
        y = torch.as_tensor(~np.isnan(steps.task_time), dtype=torch.float32, device=self.device)
        fold = scene_folds(steps, self.n_folds, self.seed)
        score = {(wd, e): 0.0 for wd in self.weight_decays for e in self.epochs}
        for k in range(self.n_folds):
            tr, ho = torch.as_tensor(fold != k), torch.as_tensor(fold == k)
            for wd in self.weight_decays:
                _, losses = self._train(Z[tr], y[tr], wd, self.epochs, Z[ho], y[ho])
                for e, v in losses.items():
                    score[(wd, e)] += v * int(ho.sum())
        self.cv_score = {f"wd={wd:g},epochs={e}": v / len(fold) for (wd, e), v in score.items()}
        self.weight_decay, self.n_epochs = min(score, key=score.get)
        self.net, _ = self._train(Z, y, self.weight_decay, (self.n_epochs,))
        self.net.eval()
        return self

    def predict(self, steps: Steps) -> np.ndarray:
        X = torch.as_tensor(self._inputs(steps), dtype=torch.float32)
        with torch.no_grad():
            return torch.sigmoid(self.net(((X - self.mu) / self.sd).to(self.device))[:, 0]).cpu().numpy()


class MLPCureProbe(CureProbe):
    """The cure probe with the MLP success head; the timing probe is passed in, already fitted."""

    name = "cure_probe_mlp"

    def __init__(self, timing: SoftmaxBinProbe, **head_kwargs):
        self.step_limit = 280.0
        self.head = MLPSuccessHead(**head_kwargs)
        self.timing = timing

    def fit(self, steps: Steps, calibration: Steps | None = None) -> "MLPCureProbe":
        self.head.fit(steps)
        return self


def paired_difference(pa, pb, y, strata, n_boot, seed) -> dict[str, dict]:
    """Metrics of `pa` minus metrics of `pb` on the same rows, with 95% intervals from resampling rows
    within each stratum (the same resamples for both)."""
    point_a, point_b = deadline_metrics(pa, y), deadline_metrics(pb, y)
    rng = np.random.default_rng(seed)
    by = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    keys = [k for k in SCORED if not k.startswith("base") and k != "share_yes"]
    reps = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in by])
        ma, mb = deadline_metrics(pa[idx], y[idx]), deadline_metrics(pb[idx], y[idx])
        for k in keys:
            reps[k].append(ma[k] - mb[k])
    out = {}
    for k in keys:
        r = np.asarray(reps[k], dtype=float)
        r = r[~np.isnan(r)]
        ci = [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))] if len(r) else [float("nan")] * 2
        out[k] = {"value": point_a[k] - point_b[k], "ci": ci}
    return out


def evaluate(root: Path, feature, cache: Path | None, workers: int, n_boot: int, seed: int) -> dict:
    ds = load_dataset(root, (feature,), cache_dir=cache, workers=workers)
    r = ds.rollouts
    fit = ds.steps(in_split(r, "fit"), feature)
    timing = SoftmaxBinProbe(penalties=(CV_PENALTY["softmax"],), n_folds=5).fit(fit.subset(~np.isnan(fit.task_time)))
    linear = CureProbe(penalties=(CV_PENALTY["cure_success_head"],), n_folds=5, timing=timing).fit(fit)
    mlp = MLPCureProbe(timing, seed=seed).fit(fit)
    print(f"MLP chose weight decay {mlp.head.weight_decay:g}, {mlp.head.n_epochs} epochs", flush=True)
    probes = {"cure_probe_linear": linear, "cure_probe_mlp": mlp}

    out = {"fit": {"n_rollouts": int(in_split(r, "fit").sum()), "n_steps": len(fit)},
           "mlp": {"hidden": mlp.head.hidden, "dropout": mlp.head.dropout, "lr": LR, "weight_decay": mlp.head.weight_decay,
                   "epochs": mlp.head.n_epochs, "cv_score": mlp.head.cv_score, "device": mlp.head.device},
           "p_success": {}, "deadline": {}}
    for tier in TIERS:
        steps = ds.steps(in_split(r, tier), feature)
        t0 = steps.at_t0()
        succ = ~np.isnan(t0.task_time)
        ps = {k: p.p_success(t0) for k, p in probes.items()}
        out["p_success"][tier] = {k: bootstrap_scores(v, succ, t0.task_id, n_boot, seed) for k, v in ps.items()}
        out["p_success"][tier]["mlp_minus_linear"] = paired_difference(
            ps["cure_probe_mlp"], ps["cure_probe_linear"], succ, t0.task_id, n_boot, seed)
        out["deadline"][tier] = {}
        for T in DEADLINES:
            for t in TIMES:
                rows = steps.subset(steps.t == t)
                y = deadline_labels(rows, T)
                pb = {k: p.p_by(rows, T - rows.t) for k, p in probes.items()}
                case = {k: bootstrap_scores(v, y, rows.task_id, n_boot, seed) for k, v in pb.items()}
                case["mlp_minus_linear"] = paired_difference(pb["cure_probe_mlp"], pb["cure_probe_linear"], y,
                                                             rows.task_id, n_boot, seed)
                out["deadline"][tier][f"T{T}_t{t}"] = case
        print(tier, "done", flush=True)
    return out


def _pct(m: dict, k: str) -> str:
    return f"{100 * m[k]['value']:.0f}%"


def render(res: dict) -> str:
    m = res["mlp"]
    L = ["# MLP versus linear success head (cure probe)", "",
         f"Fit split: {res['fit']['n_rollouts']} rollouts, {res['fit']['n_steps']} inference steps, failed rollouts "
         f"included. MLP: one hidden layer of {m['hidden']}, dropout {m['dropout']}; cross-validation chose weight "
         f"decay {m['weight_decay']:g} and {m['epochs']} epochs. The timing part is the same softmax probe in both.",
         "", "A run is called a miss below 50%. Balanced accuracy = mean of misses caught and meets called right. "
         "Differences are MLP minus linear, with 95% intervals resampling rollouts within task.", ""]
    for tier in res["deadline"]:
        L += [f"## {tier}", "", "| T | t | head | accuracy (majority) | misses caught | balanced acc. | AUROC | Brier |",
              "|---|---|---|---|---|---|---|---|"]
        for key, case in res["deadline"][tier].items():
            T, t = key[1:].split("_t")
            for name in ("cure_probe_linear", "cure_probe_mlp"):
                c = case[name]
                bal = (c["recall"]["value"] + c["miss_recall"]["value"]) / 2
                lo, hi = c["auroc"]["ci"]
                L.append(f"| {T} | {t} | {name.split('_')[-1]} | {_pct(c, 'accuracy')} ({_pct(c, 'base_accuracy')}) | "
                         f"{_pct(c, 'miss_recall')} | {100 * bal:.0f}% | {c['auroc']['value']:.3f} [{lo:.3f}, {hi:.3f}] "
                         f"| {c['brier']['value']:.3f} |")
            d = case["mlp_minus_linear"]
            L.append(f"| {T} | {t} | MLP minus linear | {100 * d['accuracy']['value']:+.0f} pts | "
                     f"{100 * d['miss_recall']['value']:+.0f} pts | | {d['auroc']['value']:+.3f} "
                     f"[{d['auroc']['ci'][0]:+.3f}, {d['auroc']['ci'][1]:+.3f}] | {d['brier']['value']:+.3f} |")
        L.append("")
    L += ["## P(success) at t = 0", "", "| tier | head | accuracy (majority) | failures caught | AUROC |",
          "|---|---|---|---|---|"]
    for tier, ms in res["p_success"].items():
        for name in ("cure_probe_linear", "cure_probe_mlp"):
            c = ms[name]
            L.append(f"| {tier} | {name.split('_')[-1]} | {_pct(c, 'accuracy')} ({_pct(c, 'base_accuracy')}) | "
                     f"{_pct(c, 'miss_recall')} | {c['auroc']['value']:.3f} |")
        d = ms["mlp_minus_linear"]["auroc"]
        L.append(f"| {tier} | MLP minus linear | | | {d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/deadline_mlp"))
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--feature-from", type=Path, default=Path("results/selection/chosen.json"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    res = evaluate(a.root, read_chosen(a.feature_from), a.cache, a.workers, a.n_boot, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "deadline_mlp.json").write_text(json.dumps(res, indent=1))
    (a.out / "deadline_mlp.md").write_text(render(res), encoding="utf-8")
    print(render(res))


if __name__ == "__main__":
    main()
