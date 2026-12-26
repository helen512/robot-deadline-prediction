"""The MLP probe under the five loss weightings of the loss ablation, next to the linear probe
(plandoc/2026-11-30-mlp-spec.md).

An MLPProbe has one hidden layer (2048 -> 256 -> ReLU -> 1) and is trained on the same feature, fit
rollouts, absolute error and row weights as the L1Probe of each variant of `loss_ablation`. Only the
form of the probe and its regularization differ: weight decay and the number of epochs, chosen
together by scene-grouped cross-validation inside the fit split, instead of a ridge penalty.

As in the ablation, `select_mlp` reads the fit and val splits only and fixes beta; the tiers are then
scored once. The linear variants are refitted and must equal `results/loss_ablation/` exactly: a
difference raises LinearMismatch. Rows are `mlp_<variant>` and `linear_<variant>`. An MLP row is the
mean over the networks (one per seed) of each error, computed inside every bootstrap replicate; it is
not the error of their average prediction.
"""

from __future__ import annotations

import contextlib
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import loss_ablation
from .dataset import Dataset, Feature, Steps
from .loss_ablation import (AFTER_T0, BETA_VARIANTS, COLUMNS, ENDPOINTS, T0_ONLY, VAL_ERRORS, VARIANTS,
                            ablation_metrics, choose_beta, evaluate_variants, render_tier, score_tiers,
                            variant_weighting)
from .metrics import N_BOOT
from .palette import GRID, MUTED, SERIES, SURFACE, TEXT, TEXT_2
from .probes import scene_folds, standardizer
from .render import feature_sentence, interval_sentence, paired_rows, predictor_rows, table_head
from .splits import successful
from .transfer import TIERS

HIDDEN = 256
LEARNING_RATE = 1e-4
BATCH_SIZE = 256
DECAYS = (1.0, 3.0, 10.0, 30.0, 100.0)
MAX_EPOCHS = 200
SEEDS = (0, 1, 2, 3, 4)
THREADS = 8  # torch threads of an MLP fit; more are far slower when the machine is shared
KINDS = ("mlp", "linear")

MAIN_PAIR = ("mlp_full", "linear_full")
PAIRS = (
    MAIN_PAIR,
    *((f"mlp_{v}", f"linear_{v}") for v in VARIANTS if v != "full"),
    *((f"mlp_{v}", "mlp_pooled") for v in VARIANTS if v != "pooled"),
    *((f"mlp_{v}", "task_median") for v in VARIANTS),
)
BLANK = tuple(f"{k}_{T0_ONLY}" for k in KINDS)
CLAIMS = tuple(f"mlp_{v}" for v in VARIANTS)


class LinearMismatch(ValueError):
    """The refitted linear variants differ from the committed loss ablation."""


# --- the probe -------------------------------------------------------------------------------


def choose_decay_and_epochs(cv_error: np.ndarray, decays) -> tuple[float, int]:
    """The decay and number of epochs (1-based) with the lowest held-out error; `cv_error` has a row
    per decay and a column per epoch. Ties go to the stronger decay, then to fewer epochs."""
    _, neg_decay, epoch = min((cv_error[i, e], -d, e + 1) for i, d in enumerate(decays)
                              for e in range(cv_error.shape[1]))
    return -float(neg_decay), int(epoch)


class _Scaling:
    """Standardizes features and centres and scales the target on the rows it is built from."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.mu, self.sd = standardizer(X)
        self.centre = y.median()
        sd = y.std()
        self.scale = sd if sd > 0 else torch.ones_like(sd)

    def features(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mu) / self.sd

    def target(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.centre) / self.scale

    def control_steps(self, out: torch.Tensor) -> torch.Tensor:
        """Network output in control steps."""
        return out * self.scale + self.centre


@contextlib.contextmanager
def _limited_threads():
    """At most THREADS torch threads, for the MLP fits only: the linear fits keep the default."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, THREADS))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _network(width: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(torch.nn.Linear(width, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))


def _train(Z: torch.Tensor, target: torch.Tensor, w: torch.Tensor, decay: float, epochs: int, seed: int,
           after_epoch=None) -> torch.nn.Sequential:
    """One network fitted to the weighted absolute error with AdamW. `seed` sets its initial weights
    and the batch order; torch's global random state is left as it was."""
    w = w / w.mean()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = _network(Z.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=decay)
        for epoch in range(epochs):
            for rows in torch.randperm(len(target)).split(BATCH_SIZE):
                opt.zero_grad()
                (w[rows] * (net(Z[rows])[:, 0] - target[rows]).abs()).mean().backward()
                opt.step()
            if after_epoch is not None:
                after_epoch(epoch, net)
    return net


class MLPProbe:
    """Point probe with one hidden layer, fitted to the absolute error of remaining control steps.

    With `weighting` (as for L1Probe) the error is weighted: rows of weight zero are left out and the
    rest are scaled to average 1. Weight decay and the number of epochs are chosen together by
    scene-grouped cross-validation (one seed), scored by the same weighted error in control steps. One
    network per entry of `seeds` is then fitted on all rows; `predict` gives a column per network."""

    name = "mlp"
    ridge_alpha = None

    def __init__(self, weighting=None, decays=None, max_epochs: int | None = None, seeds=None, n_folds: int = 5,
                 seed: int = 0):
        self.weighting = weighting
        self.decays = tuple(DECAYS if decays is None else decays)
        self.max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
        self.seeds = tuple(SEEDS if seeds is None else seeds)
        self.n_folds = n_folds
        self.seed = seed

    @_limited_threads()
    def fit(self, steps: Steps) -> "MLPProbe":
        w = np.ones(len(steps)) if self.weighting is None else np.asarray(self.weighting(steps), dtype=float)
        keep = w > 0
        steps, w = steps.subset(keep), w[keep]
        X, y, w = (torch.as_tensor(a, dtype=torch.float32) for a in (steps.X, steps.remaining, w))
        self.n_rows = len(y)
        self.cv_error = self._cross_validate(X, y, w / w.mean(), torch.as_tensor(scene_folds(steps, self.n_folds, self.seed)))
        self.decay, self.epochs = choose_decay_and_epochs(self.cv_error, self.decays)
        self._scaling = _Scaling(X, y)
        Z, target = self._scaling.features(X), self._scaling.target(y)
        self._nets = [_train(Z, target, w, self.decay, self.epochs, s) for s in self.seeds]
        return self

    def _cross_validate(self, X, y, w, fold) -> np.ndarray:
        """Held-out weighted error in control steps, one row per decay and one column per epoch."""
        error = np.zeros((len(self.decays), self.max_epochs))
        for k in range(self.n_folds):
            held = fold == k
            scaling = _Scaling(X[~held], y[~held])
            Z, target, Z_held = scaling.features(X[~held]), scaling.target(y[~held]), scaling.features(X[held])
            for i, decay in enumerate(self.decays):

                def score(epoch, net):
                    with torch.no_grad():
                        pred = scaling.control_steps(net(Z_held)[:, 0])
                    error[i, epoch] += float((w[held] * (pred - y[held]).abs()).sum())

                _train(Z, target, w[~held], decay, self.max_epochs, self.seed, score)
        return error / float(w.sum())

    def predict(self, steps: Steps) -> np.ndarray:
        Z = self._scaling.features(torch.as_tensor(steps.X, dtype=torch.float32))
        with torch.no_grad():
            columns = [self._scaling.control_steps(net(Z)[:, 0]) for net in self._nets]
        return torch.stack(columns, 1).double().numpy()


def fit_mlp_variant(train: Steps, variant: str, beta: float | None = None) -> MLPProbe:
    probe = MLPProbe(weighting=variant_weighting(variant, beta)).fit(train)
    probe.name = f"mlp_{variant}"
    return probe


def mlp_fit_info(probe: MLPProbe) -> dict:
    """The chosen decay and number of epochs, whether either is at an edge of its grid, the held-out
    weighted error they were chosen on, and the rows fitted on."""
    return {
        "decay": probe.decay,
        "epochs": probe.epochs,
        "decay_at_grid_edge": probe.decay in (probe.decays[0], probe.decays[-1]),
        "epochs_at_grid_edge": probe.epochs == probe.max_epochs,
        "cv_error": float(probe.cv_error.min()),
        "n_rows": probe.n_rows,
    }


# --- scoring ---------------------------------------------------------------------------------


def _metrics_per_seed(steps: Steps, pred: np.ndarray, metric_fn) -> dict[str, list[float]]:
    """Each metric's value for every column (network) of `pred`."""
    each = [metric_fn(steps, column) for column in np.asarray(pred).T]
    return {m: [e[m] for e in each] for m in each[0]}


def mean_over_seeds(metric_fn):
    """`metric_fn` averaged over the columns (networks) of a prediction that has several."""

    def metrics(steps: Steps, pred: np.ndarray) -> dict[str, float]:
        if np.ndim(pred) == 1:
            return metric_fn(steps, pred)
        return {m: float(np.mean(v)) for m, v in _metrics_per_seed(steps, pred, metric_fn).items()}

    return metrics


def evaluate_mlp(steps: Steps, predictions: dict, metric_fn, n_boot: int, seed: int, **kwargs) -> dict:
    """`evaluate_variants` for both kinds of probe: MLP rows are means over networks, and each of their
    metrics has the range over networks ("seed_range")."""
    ev = evaluate_variants(steps, predictions, mean_over_seeds(metric_fn), n_boot, seed, pairs=PAIRS, blank=BLANK,
                           **kwargs)
    for name, pred in predictions.items():
        if np.ndim(pred) == 2:
            for m, v in _metrics_per_seed(steps, pred, metric_fn).items():
                if m in ev["metrics"][name]:  # t0_only has no errors after t = 0
                    ev["metrics"][name][m]["seed_range"] = [min(v), max(v)]
    return ev


def errors_of(steps: Steps, probe: MLPProbe, t0_only: bool = False) -> dict[str, dict]:
    """The mean over networks, and the range, of each error of VAL_ERRORS; only the error at t = 0 of
    a t0_only probe."""
    each = _metrics_per_seed(steps, probe.predict(steps), ablation_metrics)
    return {e: {"value": float(np.mean(each[e])), "seed_range": [min(each[e]), max(each[e])]} for e, _ in VAL_ERRORS
            if not (t0_only and e in AFTER_T0)}


# --- the linear probe, refitted ----------------------------------------------------------------


def _require_equal(new, old, path: str) -> None:
    """Raise LinearMismatch at the first difference of two json values. NaN equals NaN."""
    new = json.loads(json.dumps(new))
    if isinstance(new, dict) and isinstance(old, dict) and new.keys() == old.keys():
        for k in new:
            _require_equal(new[k], old[k], f"{path}/{k}")
    elif isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        for i, (a, b) in enumerate(zip(new, old)):
            _require_equal(a, b, f"{path}/{i}")
    elif json.dumps(new) != json.dumps(old):
        raise LinearMismatch(f"the refitted linear variants differ from the loss ablation at {path}: "
                             f"{json.dumps(new)[:200]} != {json.dumps(old)[:200]}")


def check_linear_val(linear: dict, reference: dict) -> None:
    for k in ("feature", "chosen", "curve", "fitted", "evaluation"):
        _require_equal(linear[k], reference[k], f"val/{k}")


def check_linear_tier(result: dict, reference: dict) -> None:
    """The linear rows and the baselines of a tier equal the loss ablation's: their metrics and their
    differences from the task mean, intervals included."""
    tier = result["tier"]
    if result["groups"].keys() != reference["groups"].keys():
        raise LinearMismatch(f"{tier}: groups {sorted(result['groups'])} != {sorted(reference['groups'])}")
    for group, old in reference["groups"].items():
        new = result["groups"][group]
        for part in ("metrics", "difference"):
            for name, value in old[part].items():
                row = f"linear_{name}" if name in VARIANTS else name
                _require_equal(new[part][row], value, f"{tier}/{group}/{part}/{name}")


# --- the two stages ----------------------------------------------------------------------------


def select_mlp(ds: Dataset, feature: Feature, reference: Path, n_boot: int = N_BOOT, seed: int = 0
               ) -> tuple[dict, list]:
    """The validation stage: the result (both curves, the chosen betas, every variant on val) and the
    fitted MLP variants, linear variants and baselines. Reads the fit and val splits only. `reference`
    is the loss ablation's directory, which the linear variants must equal."""
    linear, models = loss_ablation.select_beta(ds, feature, n_boot, seed)
    check_linear_val(linear, json.loads((Path(reference) / "val.json").read_text()))
    print("linear variants equal the loss ablation on val", flush=True)
    linear_models, base = models[: len(VARIANTS)], models[len(VARIANTS):]
    for m in linear_models:
        m.name = f"linear_{m.name}"

    train, val = (ds.steps(successful(ds.rollouts, s), feature) for s in ("fit", "val"))
    started = time.monotonic()

    def fit(variant, beta=None) -> tuple[MLPProbe, dict]:
        probe = fit_mlp_variant(train, variant, beta)
        errors = errors_of(val, probe, t0_only=variant == T0_ONLY)
        point = {**{e: x["value"] for e, x in errors.items()},
                 "seed_range": {e: x["seed_range"] for e, x in errors.items()}, **mlp_fit_info(probe)}
        print(f"mlp_{variant:10s} beta {'' if beta is None else format(beta, '4.2f'):4s}  decay {probe.decay:5g}  "
              f"epochs {probe.epochs:3d}  val MAE at t=0 {point['mae_t0']:6.2f}  "
              f"({(time.monotonic() - started) / 60:.0f} min)", flush=True)
        return probe, point

    curve: dict[str, list[dict]] = {}
    at_fit: dict[str, dict] = {}
    fitted: dict[str, MLPProbe] = {}
    chosen: dict[str, dict] = {}
    for variant in VARIANTS:
        if variant not in BETA_VARIANTS:
            fitted[variant], at_fit[variant] = fit(variant)
            continue
        probes, curve[variant] = {}, []
        for b in sorted(loss_ablation.BETAS + ENDPOINTS):
            if b != 1:
                probes[b], point = fit(variant, b)
                curve[variant].append({"beta": b, "eligible": b in loss_ablation.BETAS, **point})
        b = choose_beta(curve[variant])
        chosen[variant] = {"beta": b, "at_grid_edge": b in (loss_ablation.BETAS[0], loss_ablation.BETAS[-1])}
        fitted[variant] = probes[b]
    # beta = 1 of either family has no online rows: it is t0_only.
    for variant in curve:
        curve[variant].append({"beta": 1.0, "eligible": False, **at_fit[T0_ONLY]})

    models = [fitted[v] for v in VARIANTS] + linear_models + base
    ev = evaluate_mlp(val, {m.name: m.predict(val) for m in models}, ablation_metrics, n_boot, seed)
    result = {
        "feature": linear["feature"],
        "criterion": "val MAE at t = 0, averaged over the seeds (fit on fit split, scored on val)",
        "betas": list(loss_ablation.BETAS),
        "seeds": list(SEEDS),
        "chosen": chosen,
        "curve": curve,
        "evaluation": ev,
        "fitted": {v: {**mlp_fit_info(fitted[v]), "fit_errors": errors_of(train, fitted[v], t0_only=v == T0_ONLY)}
                   for v in VARIANTS},
        "linear": {k: linear[k] for k in ("chosen", "curve", "fitted")},
        "n_fit_rollouts": linear["n_fit_rollouts"],
        "n_fit_steps": linear["n_fit_steps"],
    }
    return result, models


def run_mlp(ds: Dataset, feature: Feature, reference: Path, out_dir: Path, n_boot: int = N_BOOT, seed: int = 0,
            source: dict | None = None) -> tuple[dict, dict[str, dict]]:
    """Both stages. The validation files are written to `out_dir` before any tier is read."""
    tiers = [t for t in ("tier1", *TIERS) if successful(ds.rollouts, t).any()]
    missing = [t for t in tiers if not (Path(reference) / f"{t}.json").exists()]
    if missing:
        raise FileNotFoundError(f"no {', '.join(f'{t}.json' for t in missing)} in {reference}: run the ablation first")
    val, models = select_mlp(ds, feature, reference, n_boot, seed)
    val = {**(source or {}), **val}
    write_val(val, out_dir)
    results = score_tiers(ds, feature, models, n_boot, seed, tiers=tiers, evaluate_fn=evaluate_mlp,
                          main_pair=MAIN_PAIR, claims=CLAIMS)
    for t, r in results.items():
        check_linear_tier(r, json.loads((Path(reference) / f"{t}.json").read_text()))
        r["chosen"], r["linear_chosen"] = val["chosen"], val["linear"]["chosen"]
    print("linear variants equal the loss ablation on every tier", flush=True)
    return val, {t: {**(source or {}), **r} for t, r in results.items()}


# --- reports -----------------------------------------------------------------------------------


def variant_note(chosen: dict, linear_chosen: dict) -> str:
    def betas(v):
        return f"{chosen[v]['beta']:g} for the MLP probe and {linear_chosen[v]['beta']:g} for the linear probe"

    return (
        f"mlp_*: point probes with one hidden layer of {HIDDEN} units; linear_*: the L1 point probe. Both are fitted to "
        "the absolute error on the same feature and fit rollouts. The feature was picked by hand from the sweep of the "
        "linear probe. An MLP row is the mean over the networks (one per training seed) of each error, not the error of their average "
        "prediction; the range over training seeds is in parentheses. pooled: every inference step equally. k_only: every rollout "
        f"once, its steps equally. beta_only: beta = {betas('beta_only')} on the initial predictions, the rest on the "
        f"online ones pooled over rollouts. full: beta = {betas('full')} on each rollout's initial prediction, the rest "
        "shared by its K - 1 online ones. t0_only: fitted on the initial predictions only and scored at t = 0 only. Both "
        "betas were chosen on validation, by MAE at t = 0; the linear rows equal results/loss_ablation/ exactly."
    )


def _seeds_cell(entry: dict | None) -> str:
    if entry is None:
        return ""
    lo, hi = entry["seed_range"]
    return f"{entry['value']:.1f} ({lo:.1f} to {hi:.1f})"


def render_val(result: dict) -> str:
    ev = result["evaluation"]
    chosen = {"mlp": result["chosen"], "linear": result["linear"]["chosen"]}
    curves = {"mlp": result["curve"], "linear": result["linear"]["curve"]}
    lines = [
        "# MLP probe: validation",
        "",
        f"{feature_sentence(result['feature'])} Fitted on {result['n_fit_rollouts']} successful fit-split rollouts "
        f"({result['n_fit_steps']} inference steps); scored on {ev['n_rollouts']} successful val rollouts. No test tier "
        f"is read here. {interval_sentence(ev['level'], ev['n_boot'])}",
        "",
        "## Both kinds of probe, at the chosen betas",
        "",
        *table_head(COLUMNS),
        *predictor_rows(ev, COLUMNS),
        *paired_rows(ev, COLUMNS),
        "",
        variant_note(chosen["mlp"], chosen["linear"]) + " These are the scenes beta was chosen on, so the errors of "
        "beta_only and full at t = 0 are optimistic here.",
        "",
        "## The MLP fits",
        "",
        "Weight decay and epochs were chosen by 5 scene-grouped folds inside the fit split. Errors are in control steps, "
        "mean over training seeds (range over training seeds). The fit-split errors are on the rows the networks were fitted on.",
        "",
        "| variant | beta | decay | epochs | held-out loss | rows | "
        + " | ".join(f"{t}, {s}" for _, t in VAL_ERRORS for s in ("fit", "val")) + " |",
        "|---|---|---|---|---|---|" + "---|" * (2 * len(VAL_ERRORS)),
    ]
    for v in VARIANTS:
        f, on_val = result["fitted"][v], ev["metrics"][f"mlp_{v}"]
        beta = f"{chosen['mlp'][v]['beta']:g}" if v in BETA_VARIANTS else ""
        cells = [_seeds_cell(x.get(e)) for e, _ in VAL_ERRORS for x in (f["fit_errors"], on_val)]
        lines.append(f"| {v} | {beta} | {f['decay']:g} | {f['epochs']} | {f['cv_error']:.2f} | {f['n_rows']} | "
                     + " | ".join(cells) + " |")
    head = [f"{k}_{v}: {t}" for v in BETA_VARIANTS for k in KINDS for _, t in VAL_ERRORS]
    lines += [
        "",
        "## Every beta",
        "",
        "Val errors, mean over training seeds for the MLP probe. Chosen beta in bold. Beta 0 and 1 cannot be chosen; beta 1 is t0_only.",
        "",
        "| beta | " + " | ".join(head) + " |",
        "|---|" + "---|" * len(head),
    ]
    for b in sorted(tuple(result["betas"]) + ENDPOINTS):
        cells = []
        for v in BETA_VARIANTS:
            for k in KINDS:
                point = next(p for p in curves[k][v] if p["beta"] == b)
                bold = "**" if chosen[k][v]["beta"] == b else ""
                cells += [f"{bold}{point[e]:.2f}{bold}" if e in point else "" for e, _ in VAL_ERRORS]
        lines.append(f"| {b:g} | " + " | ".join(cells) + " |")

    fits = [(f"mlp_{v} beta {p['beta']:g}", p) for v, pts in curves["mlp"].items() for p in pts if p["beta"] != 1]
    fits += [(f"mlp_{v}", result["fitted"][v]) for v in VARIANTS if v not in BETA_VARIANTS]
    flagged = {
        "Chosen MLP beta": [f"mlp_{v}" for v, c in chosen["mlp"].items() if c["at_grid_edge"]],
        "Weight decay": [f"{n} (decay {p['decay']:g})" for n, p in fits if p["decay_at_grid_edge"]],
        "Number of epochs": [n for n, p in fits if p["epochs_at_grid_edge"]],
    }
    lines += ["", *(f"{what} at the edge of its grid: {', '.join(names) or 'none'}." for what, names in flagged.items()), ""]
    return "\n".join(lines)


def render_mlp_tier(result: dict) -> str:
    return render_tier(
        result, heading="MLP probe", main_pair=MAIN_PAIR,
        claims_intro="Success-claim test of every MLP variant (the official claim stays with point_probe, which is "
        "linear_pooled):",
        note=variant_note(result["chosen"], result["linear_chosen"]))


def plot_val(result: dict, path: Path) -> None:
    """Val errors against beta, for both kinds of probe and both beta variants; the chosen beta ringed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, facecolor=SURFACE)
    metrics = result["evaluation"]["metrics"]
    kinds = {"mlp": (result["curve"], result["chosen"], "-", "o"),
             "linear": (result["linear"]["curve"], result["linear"]["chosen"], "--", "s")}
    for ax, (error, title) in zip(axes, (VAL_ERRORS[0], VAL_ERRORS[2])):
        ax.set_facecolor(SURFACE)
        for kind, (curve, chosen, style, marker) in kinds.items():
            for (v, pts), color in zip(curve.items(), SERIES):
                p = [x for x in pts if error in x]
                ax.plot([x["beta"] for x in p], [x[error] for x in p], color=color, lw=2, ls=style, zorder=3)
                for x in p:
                    ring = x["beta"] == chosen[v]["beta"]
                    ax.plot(x["beta"], x[error], marker=marker, ls="", ms=11 if ring else 5, color=color,
                            mfc=SURFACE if ring or not x["eligible"] else color, mew=2.5 if ring else 1.2, zorder=4)
                ax.plot([], [], color=color, lw=2, ls=style, marker=marker, ms=5, label=f"{kind}_{v}")
            ax.axhline(metrics[f"{kind}_pooled"][error]["value"], color=MUTED if kind == "mlp" else TEXT_2, lw=1.2,
                       ls=style, label=f"{kind}_pooled", zorder=2)
        ax.set_title(f"Val {title}", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("initial weight (beta)", color=TEXT_2, fontsize=9)
        ax.set_ylabel("MAE (control steps)", color=TEXT_2, fontsize=9)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower right", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT, handlelength=3.5)
    fig.text(0.01, 0.03, "MLP: mean over training seeds. Large ring: chosen beta (lowest\n"
             "MAE at t = 0). Small hollow: not eligible; beta 1 is t0_only, not\n"
             "scored after t = 0. The y scales differ and do not start at 0.", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_val(val: dict, out_dir: Path) -> str:
    """val.{csv,json,md,png} in `out_dir`; returns the Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = [e for e, _ in VAL_ERRORS]
    kinds = {"mlp": (val["curve"], val["chosen"], val["fitted"]),
             "linear": (val["linear"]["curve"], val["linear"]["chosen"], val["linear"]["fitted"])}
    with open(out_dir / "val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probe", "variant", "beta", "eligible", "chosen", *errors, "decay", "epochs", "ridge_alpha"])

        def row(kind, v, values, info, beta=("", "", "")):
            penalty = [f"{info['decay']:g}", info["epochs"], ""] if kind == "mlp" else ["", "", f"{info['ridge_alpha']:.6g}"]
            w.writerow([kind, v, *beta, *(f"{values[e]:.4f}" if e in values else "" for e in errors), *penalty])

        for kind, (curve, chosen, fitted) in kinds.items():
            for v in VARIANTS:
                if v in BETA_VARIANTS:
                    for p in curve[v]:
                        row(kind, v, p, p, (p["beta"], p["eligible"], p["beta"] == chosen[v]["beta"]))
                else:
                    m = val["evaluation"]["metrics"][f"{kind}_{v}"]
                    row(kind, v, {e: m[e]["value"] for e in errors if e in m}, fitted[v])
    report = render_val(val)
    (out_dir / "val.json").write_text(json.dumps(val, indent=1))
    (out_dir / "val.md").write_text(report)
    plot_val(val, out_dir / "val.png")
    return report


def write_mlp(val: dict, tiers: dict[str, dict], out_dir: Path) -> str:
    """The validation files and one <tier>.{json,md} per tier in `out_dir`; returns the Markdown."""
    reports = [write_val(val, out_dir)]
    for tier, result in tiers.items():
        report = render_mlp_tier(result)
        (Path(out_dir) / f"{tier}.json").write_text(json.dumps(result, indent=1))
        (Path(out_dir) / f"{tier}.md").write_text(report)
        reports.append(report)
    return "\n".join(reports)
