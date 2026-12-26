"""Ablation of the point probe's training loss: how the absolute errors of a rollout's inference steps
are weighted (plandoc/2026-11-29-weighted-loss-spec.md).

Every variant is an L1Probe on one feature spec, fitted on the fit split; only the row weights differ:

  pooled      every inference step counts equally (the point probe of the other tables)
  k_only      every rollout counts once, its steps equally (1 / K)
  beta_only   beta on the initial predictions, 1 - beta on the online ones, pooled over rollouts
  full        beta on a rollout's initial prediction, 1 - beta shared by its K - 1 online ones
  t0_only     the initial predictions only; scored at t = 0 only, blank elsewhere

Two stages. `select_beta` reads the fit and val splits only: every beta of BETAS is fitted, and
`beta_only` and `full` each take the one with the lowest val MAE at t = 0. ENDPOINTS are fitted for
the figure and cannot be chosen (beta = 1 is t0_only). `score_tiers` then scores the five variants, with
beta fixed, on tiers 1 to 3. Nothing here replaces the point probe.
"""

from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import numpy as np

from .dataset import Dataset, Feature, Steps, describe_feature, scene_keys, task_keys
from .metrics import N_BOOT, evaluate, noise_floor_or_none, point_metrics, success_claim
from .palette import GRID, MUTED, SERIES, SURFACE, TEXT, TEXT_2
from .probes import (ElapsedTimeBaseline, ElapsedTimeMedianBaseline, InitialWeight, L1Probe, TaskMeanBaseline,
                     TaskMedianBaseline, initial_only_weights, k_weights)
from .render import ci_cell, feature_sentence, interval_sentence, paired_rows, predictor_rows, table_head
from .splits import successful
from .tier1 import TABLE_COLUMNS
from .transfer import GROUP_TITLES, TITLES, TIERS, _unseen_task_ids, transfer_metrics

BETAS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # may be chosen
ENDPOINTS = (0.0, 1.0)  # fitted and drawn, never chosen
BETA_VARIANTS = {"beta_only": False, "full": True}  # variant -> InitialWeight.per_rollout
VARIANTS = ("pooled", "k_only", "beta_only", "full", "t0_only")
T0_ONLY = "t0_only"
# The error beta is chosen on, and what is drawn and tabulated against it.
CRITERION = "mae_t0"
VAL_ERRORS = (("mae_t0", "MAE at t = 0"), ("mae_rollout", "MAE over the rollout"), ("mae_online", "MAE after t = 0"))
AFTER_T0 = ("mae_rollout", "mae_rollout_s", "mae_online")  # errors that read predictions after t = 0

MAIN_PAIR = ("full", "pooled")
PAIRS = (
    MAIN_PAIR,
    *(("full", b) for b in ("k_only", "beta_only", T0_ONLY)),
    *((v, "pooled") for v in ("k_only", "beta_only", T0_ONLY)),
    *((v, "task_median") for v in VARIANTS),
)
COLUMNS = tuple(c for col in TABLE_COLUMNS for c in (
    (col, ("mae_online", "MAE after t=0 (steps)", ".1f")) if col[0] == "mae_rollout" else (col,)))
TRANSFER_COLUMNS = COLUMNS + (("spearman_within_t0", "within-task Spearman t=0", ".2f"),)


def _with_online(metric_fn):
    """`metric_fn` plus `mae_online`: the mean absolute error of a rollout's online predictions (t > 0),
    averaged over rollouts, each counting once."""

    def metrics(steps: Steps, pred: np.ndarray) -> dict[str, float]:
        online = steps.t > 0
        err = np.abs(np.asarray(pred, float) - steps.remaining)[online]
        _, inv, n = np.unique(steps.rollout[online], return_inverse=True, return_counts=True)
        mae = float(np.mean(np.bincount(inv, err) / n)) if len(n) else float("nan")
        return {**metric_fn(steps, pred), "mae_online": mae}

    return metrics


ablation_metrics = _with_online(point_metrics)
transfer_ablation_metrics = _with_online(transfer_metrics)


def variant_weighting(variant: str, beta: float | None = None):
    """The L1Probe `weighting` of a variant; `beta` for beta_only and full only."""
    if variant in BETA_VARIANTS:
        return InitialWeight(beta, BETA_VARIANTS[variant])
    return {"pooled": None, "k_only": k_weights, T0_ONLY: initial_only_weights}[variant]


def fit_variant(train: Steps, variant: str, beta: float | None = None) -> L1Probe:
    probe = L1Probe(weighting=variant_weighting(variant, beta)).fit(train)
    probe.name = variant
    return probe


def fit_info(probe: L1Probe) -> dict:
    """The fitted penalty (absolute, and per row fitted on), whether it is at an edge of its grid, the
    relative duality gap reached, and the rows fitted on."""
    n = len(probe._solver.y)
    return {
        "ridge_alpha": probe.alpha,
        "relative_alpha": probe.alpha / n,
        "alpha_at_grid_edge": bool(probe.alpha in (probe.relative_alphas[[0, -1]] * n).tolist()),
        "gap": float(probe._solver.gap.max()),
        "n_rows": n,
    }


def blank_after_t0(evaluation: dict, name: str = T0_ONLY) -> dict:
    """Drop the errors after t = 0 of predictor `name` from a metrics.evaluate result, and from every
    paired difference it is part of."""
    parts = [evaluation["metrics"].get(name), evaluation.get("difference", {}).get(name)]
    parts += [v for k, v in evaluation.get("paired", {}).items() if name in k.split(" minus ")]
    for part in parts:
        for m in AFTER_T0:
            (part or {}).pop(m, None)
    return evaluation


def evaluate_variants(steps: Steps, predictions: dict, metric_fn, n_boot: int, seed: int, pairs=PAIRS,
                      blank=(T0_ONLY,), **kwargs) -> dict:
    """metrics.evaluate against task_mean with the paired differences `pairs`, the predictors `blank`
    blank after t = 0. Their predictions there are NaN, so that they cannot enter any number."""
    preds = dict(predictions)
    for name in blank:
        start = (steps.t == 0).reshape(-1, *[1] * (np.ndim(preds[name]) - 1))
        preds[name] = np.where(start, preds[name], np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        ev = evaluate(steps, preds, reference="task_mean", metric_fn=metric_fn, n_boot=n_boot, seed=seed,
                      pairs=list(pairs), **kwargs)
    for name in blank:
        blank_after_t0(ev, name)
    return ev


def baselines(train: Steps) -> list:
    return [b.fit(train) for b in (TaskMeanBaseline(), TaskMedianBaseline(), ElapsedTimeBaseline(),
                                   ElapsedTimeMedianBaseline())]


def choose_beta(points: list[dict]) -> float:
    """The beta of BETAS with the lowest val MAE at t = 0; the smaller of a tie."""
    return min((p for p in points if p["beta"] in BETAS), key=lambda p: (p[CRITERION], p["beta"]))["beta"]


def select_beta(ds: Dataset, feature: Feature, n_boot: int = N_BOOT, seed: int = 0) -> tuple[dict, list]:
    """The validation stage: the result (curve, chosen betas, the five variants on val) and the five
    fitted variants followed by the fitted baselines. Reads the fit and val splits only."""
    train, val = (ds.steps(successful(ds.rollouts, s), feature) for s in ("fit", "val"))
    if len(train) == 0 or len(val) == 0:
        raise ValueError(f"need fit and val rollouts; got {len(train)} fit steps, {len(val)} val steps")
    points: dict[str, list[dict]] = {}
    fitted: dict[str, L1Probe] = {}
    for variant in VARIANTS:
        if variant not in BETA_VARIANTS:
            fitted[variant] = fit_variant(train, variant)
            continue
        probes = {b: fit_variant(train, variant, b) for b in sorted(BETAS + ENDPOINTS) if b != 1}
        points[variant] = []
        for b, p in probes.items():
            m = ablation_metrics(val, p.predict(val))
            points[variant].append({"beta": b, "eligible": b in BETAS, **{e: m[e] for e, _ in VAL_ERRORS}, **fit_info(p)})
            print(f"{variant:10s} beta {b:4.2f}  val MAE at t=0 {m['mae_t0']:6.2f}  after {m['mae_online']:6.2f}", flush=True)
        fitted[variant] = probes[choose_beta(points[variant])]
    # beta = 1 of either family has no online rows: it is t0_only.
    end = fitted[T0_ONLY]
    at_one = {"beta": 1.0, "eligible": False, "mae_t0": ablation_metrics(val, end.predict(val))["mae_t0"], **fit_info(end)}
    chosen = {}
    for variant, pts in points.items():
        pts.append(dict(at_one))
        b = choose_beta(pts)
        chosen[variant] = {"beta": b, "at_grid_edge": b in (BETAS[0], BETAS[-1])}
    models = [fitted[v] for v in VARIANTS] + baselines(train)
    ev = evaluate_variants(val, {m.name: m.predict(val) for m in models}, ablation_metrics, n_boot, seed)
    err = np.abs(fitted["pooled"].predict(val) - val.remaining)
    result = {
        "feature": describe_feature(feature),
        "criterion": "val MAE at t = 0 (fit on fit split, scored on val)",
        "betas": list(BETAS),
        "chosen": chosen,
        "curve": points,
        "evaluation": ev,
        "fitted": {v: fit_info(fitted[v]) for v in VARIANTS},
        "pooled_val_mae_all_steps": float(err.mean()),  # comparable with chosen.json's val_mae
        "n_fit_rollouts": int(len(np.unique(train.rollout))),
        "n_fit_steps": len(train),
    }
    return result, models


def score_tiers(ds: Dataset, feature: Feature, models: list, n_boot: int = N_BOOT, seed: int = 0,
                tiers=("tier1", *TIERS), evaluate_fn=evaluate_variants, main_pair=MAIN_PAIR,
                claims=VARIANTS) -> dict[str, dict]:
    """The fitted `models` scored on each tier's successful rollouts; tier 3 pooled and per suite.
    `evaluate_fn` is called as `evaluate_variants` is, without its pairs and blank."""
    r = ds.rollouts
    out = {}
    for tier in tiers:
        mask = successful(r, tier)
        if not mask.any():
            continue
        steps = ds.steps(mask, feature)
        metric_fn = ablation_metrics
        suite = r["suite"].to_numpy(str)[steps.rollout]
        labels = {}
        if tier != "tier1":
            labels = {"scene": scene_keys(suite, steps.task_id, steps.scene_id), "stratum": task_keys(suite, steps.task_id)}
            steps, metric_fn = _unseen_task_ids(steps, suite), transfer_ablation_metrics
        preds = {m.name: m.predict(steps) for m in models}
        groups = {"all": evaluate_fn(steps, preds, metric_fn, n_boot, seed, **labels)}
        if tier == "tier3":
            for s in sorted(set(suite)):
                keep = suite == s
                groups[s] = evaluate_fn(steps.subset(keep), {k: v[keep] for k, v in preds.items()}, metric_fn, n_boot,
                                        seed, **{k: v[keep] for k, v in labels.items()})
        out[tier] = {
            "tier": tier,
            "feature": describe_feature(feature),
            "groups": groups,
            "main_comparison": groups["all"]["paired"][" minus ".join(main_pair)]["mae_t0"],
            "noise_floor": noise_floor_or_none(r, split=tier, n_boot=n_boot, seed=seed),
        }
    if "tier1" in out:
        ev = out["tier1"]["groups"]["all"]
        out["tier1"]["success_claims"] = {
            v: {ref: success_claim(ev, v, reference=None if ref == "task_mean" else ref)
                for ref in ("task_mean", "task_median")} for v in claims}
    return out


def run_ablation(ds: Dataset, feature: Feature, n_boot: int = N_BOOT, seed: int = 0) -> tuple[dict, dict[str, dict]]:
    val, models = select_beta(ds, feature, n_boot, seed)
    tiers = score_tiers(ds, feature, models, n_boot, seed)
    for t in tiers.values():
        t["chosen"] = val["chosen"]
    return val, tiers


def variant_note(chosen: dict) -> str:
    return (
        "All variants are the L1 point probe on the same feature; only the weights of its training errors differ. "
        "pooled: every inference step equally (the point probe of the other tables). k_only: every rollout once, its "
        f"steps equally. beta_only: beta = {chosen['beta_only']['beta']:g} on the initial predictions, the rest on the "
        f"online ones pooled over rollouts. full: beta = {chosen['full']['beta']:g} on each rollout's initial "
        "prediction, the rest shared by its K - 1 online ones. t0_only: fitted on the initial predictions only and "
        "scored at t = 0 only. Both betas were chosen on validation, by MAE at t = 0."
    )


def _fmt(p: dict, key: str) -> str:
    return f"{p[key]:.2f}" if key in p else ""


def render_val(result: dict) -> str:
    ev = result["evaluation"]
    edge = [v for v, c in result["chosen"].items() if c["at_grid_edge"]]
    lines = [
        "# Loss ablation: validation",
        "",
        f"{feature_sentence(result['feature'])} Fitted on {result['n_fit_rollouts']} successful fit-split rollouts "
        f"({result['n_fit_steps']} inference steps); scored on {ev['n_rollouts']} successful val rollouts. No test tier "
        f"is read here. {interval_sentence(ev['level'], ev['n_boot'])}",
        "",
        "## The five variants, at the chosen betas",
        "",
        *table_head(COLUMNS),
        *predictor_rows(ev, COLUMNS),
        *paired_rows(ev, COLUMNS),
        "",
        variant_note(result["chosen"]) + " These are the scenes beta was chosen on, so the errors of beta_only and full "
        "at t = 0 are optimistic here.",
        "",
        "## Every beta",
        "",
        "Chosen beta in bold. Beta 0 and 1 cannot be chosen; beta 1 is t0_only.",
        "",
        "| beta | " + " | ".join(f"{v}: {t}" for v in BETA_VARIANTS for _, t in VAL_ERRORS) + " |",
        "|---|" + "---|" * (len(BETA_VARIANTS) * len(VAL_ERRORS)),
    ]
    by_beta = {v: {p["beta"]: p for p in pts} for v, pts in result["curve"].items()}
    for b in sorted(BETAS + ENDPOINTS):
        cells = []
        for v in BETA_VARIANTS:
            bold = "**" if result["chosen"][v]["beta"] == b else ""
            cells += [f"{bold}{c}{bold}" if (c := _fmt(by_beta[v][b], e)) else "" for e, _ in VAL_ERRORS]
        lines.append(f"| {b:g} | " + " | ".join(cells) + " |")
    at_edge = [f"{v} beta {p['beta']:g}" for v, pts in result["curve"].items() for p in pts if p["alpha_at_grid_edge"]]
    at_edge += [v for v, f in result["fitted"].items() if v not in BETA_VARIANTS and f["alpha_at_grid_edge"]]
    gap = max(p["gap"] for pts in (*result["curve"].values(), result["fitted"].values()) for p in pts)
    lines += [
        "",
        "Chosen beta at the edge of its grid: " + (", ".join(edge) or "none") + ". Ridge penalty at the edge of its "
        "grid: " + (", ".join(at_edge) or "none") + f". Largest relative duality gap of a fit: {gap:.1e}.",
        "",
    ]
    return "\n".join(lines)


CLAIMS_INTRO = "Success-claim test of every variant (the official claim stays with point_probe, which is pooled):"


def render_tier(result: dict, heading: str = "Loss ablation", main_pair=MAIN_PAIR, claims_intro: str = CLAIMS_INTRO,
                note: str | None = None) -> str:
    tier = result["tier"]
    columns = COLUMNS if tier == "tier1" else TRANSFER_COLUMNS
    first = result["groups"]["all"]
    title = TITLES.get(tier, "Tier 1: held-out scenes of the seen tasks")
    main = result["main_comparison"]
    lines = [
        f"# {heading}, {title[0].lower()}{title[1:]}",
        "",
        f"{feature_sentence(result['feature'])} Every predictor is fitted once on the fit split, with no retraining. "
        f"{interval_sentence(first['level'], first['n_boot'])}",
        "",
        f"**{'Main comparison' if tier == 'tier1' else 'Secondary: the main comparison on this tier'}: "
        f"{' minus '.join(main_pair)}, MAE at t = 0: {ci_cell(main, '+.2f')} control steps.** Every other difference "
        "is secondary.",
        "",
    ]
    for group, ev in result["groups"].items():
        if len(result["groups"]) > 1:
            lines += [f"## {GROUP_TITLES.get(group, group)}", ""]
        lines += [f"{ev['n_rollouts']} rollouts, {ev['n_steps']} inference steps, {ev['n_scenes']} scenes.", "",
                  *table_head(columns), *predictor_rows(ev, columns), *paired_rows(ev, columns), ""]
    floor = result["noise_floor"]
    if floor is not None:
        lines += [f"Noise floor: MAE t=0 {ci_cell(floor['mae_t0'])} steps, over {floor['n_scenes']} scenes with at least "
                  "two successful noise seeds.", ""]
    if "success_claims" in result:
        lines += [claims_intro, ""]
        lines += [f"- {c['statement']}" for claims in result["success_claims"].values() for c in claims.values()]
        lines.append("")
    if tier != "tier1":
        lines += ["No task of this tier is in training, so task_mean and task_median are over all training rollouts.", ""]
    return "\n".join(lines + [variant_note(result["chosen"]) if note is None else note, ""])


def plot_val(result: dict, path: Path) -> None:
    """Val errors against beta: the initial prediction's, and the online predictions'. One line per
    beta variant, the chosen beta ringed; the variants without beta are reference lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, facecolor=SURFACE)
    metrics = result["evaluation"]["metrics"]
    for ax, (error, title) in zip(axes, (VAL_ERRORS[0], VAL_ERRORS[2])):
        ax.set_facecolor(SURFACE)
        for (v, pts), color, marker in zip(result["curve"].items(), SERIES, "os"):
            p = [x for x in pts if error in x]
            ax.plot([x["beta"] for x in p], [x[error] for x in p], color=color, lw=2, zorder=3)
            for x in p:
                chosen = x["beta"] == result["chosen"][v]["beta"]
                ax.plot(x["beta"], x[error], marker=marker, ls="", ms=11 if chosen else 6, color=color,
                        mfc=SURFACE if chosen or not x["eligible"] else color, mew=2.5 if chosen else 1.2, zorder=4)
            ax.plot([], [], color=color, lw=2, marker=marker, ms=6, label=v)
        for name, style in (("pooled", "--"), ("k_only", ":")):
            ax.axhline(metrics[name][error]["value"], color=MUTED if name == "pooled" else TEXT_2, lw=1.2, ls=style,
                       label=name, zorder=2)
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
    fig.legend(handles, names, loc="lower right", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.03, "Large ring: chosen beta (lowest MAE at t = 0). Small hollow: not eligible; beta 1 is t0_only, "
             "not scored after t = 0.\nThe panels have different y scales, not starting at 0.", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_ablation(val: dict, tiers: dict[str, dict], out_dir: Path) -> str:
    """val.{csv,json,md,png} and one <tier>.{json,md} per tier in `out_dir`; returns the Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = [e for e, _ in VAL_ERRORS]
    with open(out_dir / "val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "beta", "eligible", "chosen", *errors, "ridge_alpha"])
        for v in VARIANTS:
            if v in BETA_VARIANTS:
                for p in val["curve"][v]:
                    w.writerow([v, p["beta"], p["eligible"], p["beta"] == val["chosen"][v]["beta"],
                                *(f"{p[e]:.4f}" if e in p else "" for e in errors), f"{p['ridge_alpha']:.6g}"])
            else:
                m = val["evaluation"]["metrics"][v]
                w.writerow([v, "", "", "", *(f"{m[e]['value']:.4f}" if e in m else "" for e in errors),
                            f"{val['fitted'][v]['ridge_alpha']:.6g}"])
    reports = []
    for stem, result, report in [("val", val, render_val(val))] + [(t, r, render_tier(r)) for t, r in tiers.items()]:
        (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=1))
        (out_dir / f"{stem}.md").write_text(report)
        reports.append(report)
    plot_val(val, out_dir / "val.png")
    return "\n".join(reports)
