"""Analysis commands.

Every table and figure of the results report, from the stored rollout records, with one feature spec:

  python -m time_probe.analysis all data/bulk/rollouts --out results

`all` writes results/bulk/ (manifest data/bulk/jobs.jsonl), results/pilot*/ (one per
data/pilot*/rollouts), results/spread/, results/selection/ (the layer x pooling sweep, about an hour
on the bulk data, and the geometry baseline's design), results/{tier1,distribution,transfer,curve}/
and results/chunking/ (records in data/chunking/rollouts). --skip-select reads the feature spec from
--feature-from (default <out>/selection/chosen.json) instead; --chunking/--pilots give other record
directories, --skip-chunking/--skip-pilots leave those steps out. The chunking step reads the
inference latency from --latency (default <out>/latency/latency.json, written on a GPU by
scripts/latency.py; never rerun here). The single steps (each writes <stem>.json and <stem>.md, and
figures, into its --out directory):

  python -m time_probe.analysis select data/bulk/rollouts --out results/selection
  python -m time_probe.analysis spread data/bulk/rollouts --out results/spread
  python -m time_probe.analysis table data/bulk/rollouts --out results/tier1 [--feature-from results/selection/chosen.json]
  python -m time_probe.analysis distribution data/bulk/rollouts --out results/distribution [--feature-from ...]
  python -m time_probe.analysis transfer data/bulk/rollouts --out results/transfer [--feature-from ...]
  python -m time_probe.analysis curve data/bulk/rollouts --out results/curve [--sizes 25 50 100 160] [--feature-from ...]
  python -m time_probe.analysis chunking data/bulk/rollouts data/chunking/rollouts --out results/chunking \\
      --latency results/latency/latency.json --feature-from results/selection/chosen.json

The layer-0 input step is not part of `all`. It reads only the layer-0 set (the records the embed
backfill filled) and compares against --feature-from (default results/selection/chosen.json, with
the geometry design from geometry_baseline.json next to it):

  python -m time_probe.analysis embed data/bulk/rollouts [--out results/embed] [--feature-from ...]

The STL deadline steps are not part of `all` either. They fit on every fit-split rollout, failed
ones included (survival.py), and score the probability of finishing by a deadline T (deadline.py);
generalization also needs the multisuite records (manifest set `multisuite`), and with --perturbed the
perturbed_suites records:

  python -m time_probe.analysis deadline data/bulk/rollouts [--out results/deadline] [--feature-from ...]
  python -m time_probe.analysis generalization data/bulk/rollouts data/multisuite/rollouts \
      [--out results/generalization] [--feature-from ...]

The task-time histogram of one split, pooled and per task, is not part of `all` either (metadata
only; hist.py's functions draw any other grouped values):

  python -m time_probe.analysis hist data/bulk/rollouts [--out results/hist] [--split fit] [--bin-width 10]

The layer x pooling sweep of the L1 point probe, with the error over all steps and at t = 0, is run on
its own too (it chooses nothing and leaves the selection's files alone):

  python -m time_probe.analysis sweep data/bulk/rollouts [--out results/selection] [--cache ...]

The ablation of the point probe's training loss (row weights; beta chosen on validation, then every
variant scored on tiers 1 to 3) is not part of `all` and changes no other result:

  python -m time_probe.analysis ablation data/bulk/rollouts [--out results/loss_ablation] [--feature-from ...]

The MLP probe next to the linear probe under the same five losses (not part of `all`; needs the loss
ablation's results, which its linear rows must equal):

  python -m time_probe.analysis mlp data/bulk/rollouts [--out results/mlp] [--loss-ablation results/loss_ablation]

Feature and geometry caches default to cache/features/<dataset>; the geometry goes in the feature
cache unless --geometry-cache says otherwise. The embed step caches its features and geometry in
<cache>/layer0/. The bulk report alone: scripts/bulk_report.py. Run
inside the pixi env (see scripts/libero_python.sh), from the repo root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ..bulk_report import write_bulk_report
from ..pilot_report import write_pilot_report
from .chunking import chunking_table, horizon1_criterion, plot_chunking, render_chunking
from . import deadline as deadline_step
from . import generalization as generalization_step
from .curve import N_DRAWS, SIZES, data_curve, plot_curve, render_curve
from .dataset import DEFAULT_FEATURE, Feature, FeatureSpec, describe_feature, feature_name, load_dataset, read_rollouts
from .distribution import evaluate_distribution, render_distribution
from .embed import CACHE_SUBDIR as EMBED_CACHE, layer0_results
from .geometry import load_with_geometry
from .hist import BIN_WIDTH, plot_histogram, render_histogram, task_time_histogram
from .loss_ablation import run_ablation, write_ablation
from .metrics import N_BOOT
from .mlp import run_mlp, write_mlp
from .probes import GEOMETRY_DESIGNS, GEOMETRY_FIT_ON
from .selection import choose_geometry_baseline, read_chosen, render_geometry_choice, run_selection, write_selection
from .spread import render_spread, spread_summary
from .sweep import run_sweep, write_sweep
from .tier1 import render_tier1, tier1_table
from .transfer import render_transfer, transfer_tables

REPO = Path(__file__).resolve().parents[2]


def default_cache(root: Path) -> Path:
    """Per-dataset feature cache under the repo's git-ignored cache/."""
    root = Path(root).resolve()
    return REPO / "cache" / "features" / f"{root.parent.name}_{root.name}_{hashlib.sha1(str(root).encode()).hexdigest()[:8]}"


def write_result(out: Path, stem: str, result: dict, report: str) -> str:
    """<out>/<stem>.json and <out>/<stem>.md; returns the Markdown."""
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1))
    (out / f"{stem}.md").write_text(report)
    return report


# One function per step: each writes its files under `out` and returns the markdown it wrote.


def run_select(rollouts: Path, out: Path, cache: Path, geometry_cache: Path, workers: int, n_boot: int,
               seed: int) -> str:
    """The feature selection (sweep.csv, selection.json, chosen.json) and the geometry baseline's
    design (geometry_baseline.json and .md), both on the validation split."""
    result = run_selection(rollouts, cache_dir=cache / "fit_val", workers=workers)
    result = {"rollouts": str(rollouts), **result}
    write_selection(result, out)
    chosen = read_chosen(out / "chosen.json")
    load_dataset(rollouts, chosen, cache_dir=cache, workers=workers)  # extract for every rollout
    lines = []
    for r in (result["best_single"], result["concat"], *result["expert"], result["task_mean"]):
        overall = f"{r['val_mae']:7.2f}" if "val_mae" in r else "      -"
        lines.append(f"{r['name']:28s} val MAE {overall}  at t=0 {r['val_mae_t0']:7.2f}")
    lines.append(f"lowest val MAE: {result['chosen']['name']}; chosen.json: {feature_name(chosen)}")
    ds = load_with_geometry(rollouts, (), cache, geometry_cache, workers)
    geometry = {"rollouts": str(rollouts), **choose_geometry_baseline(ds, n_boot=n_boot, seed=seed)}
    lines.append(write_result(out, GEOMETRY_CHOICE, geometry, render_geometry_choice(geometry)))
    return "\n".join(lines)


GEOMETRY_CHOICE = "geometry_baseline"


def geometry_fit_on_from(path: Path) -> str:
    """The geometry design chosen on validation, from the selection step's geometry_baseline.json."""
    return json.loads(Path(path).read_text())["chosen"]


def geometry_design(path: Path, required: bool = False) -> str:
    """The geometry design chosen on validation, from the geometry_baseline.json at `path`. If there
    is none, the default design GEOMETRY_FIT_ON (with a note), or an error if `required`."""
    if path.exists():
        return geometry_fit_on_from(path)
    if required:
        raise SystemExit(f"no geometry choice at {path}")
    print(f"no geometry choice at {path}: geometry baseline design {GEOMETRY_FIT_ON}", flush=True)
    return GEOMETRY_FIT_ON


def run_spread(rollouts: Path, out: Path, n_boot: int, seed: int) -> str:
    result = {"rollouts": str(rollouts), **spread_summary(read_rollouts(rollouts), n_boot=n_boot, seed=seed)}
    return write_result(out, "spread", result, render_spread(result))


def run_table(rollouts: Path, feature: Feature, out: Path, cache: Path, geometry_cache: Path, workers: int,
              n_boot: int, seed: int, geometry_fit_on: str = GEOMETRY_FIT_ON) -> str:
    result = tier1_table(rollouts, feature, cache_dir=cache, geometry_cache_dir=geometry_cache, workers=workers,
                         n_boot=n_boot, seed=seed, geometry_fit_on=geometry_fit_on)
    result = {"rollouts": str(rollouts), **result}
    return write_result(out, "tier1_table", result, render_tier1(result))


def run_distribution(rollouts: Path, feature: Feature, out: Path, cache: Path, workers: int, n_boot: int,
                     seed: int) -> str:
    result = evaluate_distribution(rollouts, feature, cache_dir=cache, workers=workers, n_boot=n_boot, seed=seed)
    result = {"rollouts": str(rollouts), **result}
    return write_result(out, "distribution", result, render_distribution(result))


def run_transfer(rollouts: Path, feature: Feature, out: Path, cache: Path, geometry_cache: Path, workers: int,
                 n_boot: int, seed: int, geometry_fit_on: str = GEOMETRY_FIT_ON) -> str:
    tables = transfer_tables(rollouts, feature, cache_dir=cache, geometry_cache_dir=geometry_cache, workers=workers,
                             n_boot=n_boot, seed=seed, geometry_fit_on=geometry_fit_on)
    reports = []
    for tier, result in tables.items():
        result = {"rollouts": str(rollouts), **result}
        reports.append(write_result(out, f"{tier}_table", result, render_transfer(result)))
    return "\n".join(reports)


def run_curve(rollouts: Path, feature: Feature, out: Path, cache: Path, workers: int, n_boot: int, seed: int,
              sizes=SIZES, n_draws: int = N_DRAWS) -> str:
    result = data_curve(rollouts, feature, sizes=tuple(sizes), n_draws=n_draws, cache_dir=cache, workers=workers,
                        n_boot=n_boot, seed=seed)
    result = {"rollouts": str(rollouts), **result}
    report = write_result(out, "curve", result, render_curve(result))
    plot_curve(result, out / "curve.png")
    return report


def latency_ms_from(path: Path) -> float:
    """The median inference latency in a json that scripts/latency.py wrote."""
    return float(json.loads(Path(path).read_text())["latency_ms"])


def run_chunking(rollouts: Path, chunk_rollouts: Path, feature: Feature, out: Path, cache: Path, chunk_cache: Path,
                 latency_ms: float, latency_source: Path | None, workers: int, n_boot: int, seed: int) -> str:
    result = chunking_table(rollouts, chunk_rollouts, latency_ms=latency_ms, feature=feature, bulk_cache=cache,
                            chunk_cache=chunk_cache, workers=workers, n_boot=n_boot, seed=seed)
    decision = horizon1_criterion(result)
    result = {"rollouts": str(rollouts), "chunk_rollouts": str(chunk_rollouts),
              "latency_source": str(latency_source) if latency_source else None, **result, "horizon1": decision}
    report = write_result(out, "chunking", result, render_chunking(result, decision))
    plot_chunking(result, out / "chunking.png")
    return report


def run_embed(rollouts: Path, compare: Feature, out: Path, cache: Path, workers: int, n_boot: int, seed: int,
              geometry_fit_on: str = GEOMETRY_FIT_ON) -> str:
    """The layer-0 input step (embed.py): pooling, tier1_table, tier2_table and distribution
    (.json and .md) in `out`. Only the layer-0 set's records are opened; its features and geometry
    are cached in <cache>/layer0/, apart from the whole-dataset cache in <cache>."""
    results = layer0_results(rollouts, compare, cache / EMBED_CACHE, workers=workers, n_boot=n_boot, seed=seed,
                             geometry_fit_on=geometry_fit_on)
    return "\n".join(write_result(out, stem, {"rollouts": str(rollouts), **result}, report)
                     for stem, (result, report) in results.items())


def run_hist(rollouts: Path, out: Path, split: str, bin_width: float = BIN_WIDTH) -> str:
    result = {"rollouts": str(rollouts), **task_time_histogram(read_rollouts(rollouts), split, bin_width)}
    report = write_result(out, f"{split}_task_time", result, render_histogram(result))
    plot_histogram(result, out / f"{split}_task_time.png")
    return report


def run_l1_sweep(rollouts: Path, out: Path, cache: Path, workers: int) -> str:
    return write_sweep({"rollouts": str(rollouts), **run_sweep(rollouts, cache / "fit_val", workers)}, out)


def run_loss_ablation(rollouts: Path, feature: Feature, out: Path, cache: Path, workers: int, n_boot: int,
                      seed: int) -> str:
    ds = load_dataset(rollouts, (feature,), cache_dir=cache, workers=workers)
    val, tiers = run_ablation(ds, feature, n_boot=n_boot, seed=seed)
    source = {"rollouts": str(rollouts)}
    return write_ablation({**source, **val}, {t: {**source, **r} for t, r in tiers.items()}, out)


def run_mlp_probe(rollouts: Path, feature: Feature, reference: Path, out: Path, cache: Path, workers: int, n_boot: int,
                  seed: int) -> str:
    ds = load_dataset(rollouts, (feature,), cache_dir=cache, workers=workers)
    val, tiers = run_mlp(ds, feature, reference, out, n_boot=n_boot, seed=seed, source={"rollouts": str(rollouts)})
    return write_mlp(val, tiers, out)


def _has_records(d: Path) -> bool:
    return d.is_dir() and any(d.glob("*.json"))


def run_all(args) -> None:
    """Bulk report, pilot reports, task-time spread, selection (feature spec and geometry design),
    tier-1 table, distribution probes, tier-2/3 tables, the data-needed curve and the chunking
    experiment, in that order, every probe step with the same feature spec. The chunking records and
    the pilots are found next to the bulk records' directory (<rollouts>/../../chunking/rollouts and
    every <rollouts>/../../pilot*/rollouts) unless given or skipped."""
    out, rollouts = args.out, args.rollouts
    data_root = rollouts.resolve().parent.parent
    jobs = args.jobs or rollouts.parent / "jobs.jsonl"
    chosen_path = args.feature_from or out / "selection" / "chosen.json"
    geometry_path = out / "selection" / f"{GEOMETRY_CHOICE}.json"
    latency = args.latency or out / "latency" / "latency.json"
    chunking = None
    if not args.skip_chunking:
        chunking = args.chunking or data_root / "chunking" / "rollouts"
        if not _has_records(chunking):
            if args.chunking is not None:
                raise SystemExit(f"no chunking records in {chunking}")
            print(f"no chunking records at {chunking}: the chunking step is skipped", flush=True)
            chunking = None
    pilots = [] if args.skip_pilots else args.pilots or sorted(
        p for p in data_root.glob("pilot*/rollouts") if _has_records(p))
    if not jobs.exists():
        raise SystemExit(f"no collection manifest at {jobs}; pass --jobs")
    if chunking is not None and not latency.exists():
        raise SystemExit(f"no latency measurement at {latency} for the chunking step: run scripts/latency.py "
                         "on a GPU, pass --latency, or pass --skip-chunking")
    if args.skip_select and not chosen_path.exists():
        raise SystemExit(f"no feature spec at {chosen_path}: drop --skip-select to run the selection, "
                         "or pass --feature-from a chosen.json")
    cache = args.cache or default_cache(rollouts)
    geometry_cache = args.geometry_cache or cache
    run = dict(workers=args.workers, n_boot=args.n_boot, seed=args.seed)

    def show(name: str, report: str) -> None:
        print(f"\n==== {name} ====\n{report}", flush=True)

    bulk = write_bulk_report(jobs, rollouts, out / "bulk")
    show("bulk", (out / "bulk" / "report.md").read_text())
    if not bulk["ok"]:
        print("warning: the bulk report found missing or inconsistent records (see bulk/report.md)", flush=True)
    for pilot in pilots:
        write_pilot_report(pilot, out / pilot.parent.name)
        show(pilot.parent.name, (out / pilot.parent.name / "report.md").read_text())
    show("spread", run_spread(rollouts, out / "spread", args.n_boot, args.seed))
    if not args.skip_select:
        show("selection", run_select(rollouts, out / "selection", cache, geometry_cache, **run))
    feature = read_chosen(chosen_path)
    print(f"feature spec from {chosen_path}: {describe_feature(feature)}", flush=True)
    fit_on = geometry_design(geometry_path)
    print(f"geometry baseline design: {fit_on}", flush=True)
    show("tier1", run_table(rollouts, feature, out / "tier1", cache, geometry_cache, **run, geometry_fit_on=fit_on))
    show("distribution", run_distribution(rollouts, feature, out / "distribution", cache, **run))
    show("transfer", run_transfer(rollouts, feature, out / "transfer", cache, geometry_cache, **run,
                                  geometry_fit_on=fit_on))
    show("curve", run_curve(rollouts, feature, out / "curve", cache, **run))
    if chunking is not None:
        chunk_cache = args.chunk_cache or default_cache(chunking)
        show("chunking", run_chunking(rollouts, chunking, feature, out / "chunking", cache, chunk_cache,
                                      latency_ms_from(latency), latency, **run))


def _feature(args) -> Feature:
    if args.feature_from is not None:
        return read_chosen(args.feature_from)
    return FeatureSpec(layer=args.layer, pool=args.pool)


def _step(sub, name: str, help: str, out_help: str, feature: bool = True,
          out_default: Path | None = None) -> argparse.ArgumentParser:
    """A subcommand with the arguments every step shares: the records, --out (required unless
    `out_default`), the feature cache, the feature spec (unless `feature` is False) and the run settings."""
    p = sub.add_parser(name, help=help)
    p.add_argument("rollouts", type=Path, help="directory of rollout records")
    p.add_argument("--out", type=Path, required=out_default is None, default=out_default, help=out_help)
    p.add_argument("--cache", type=Path, help="feature cache directory (default: cache/features/<dataset>)")
    if feature:
        p.add_argument("--layer", type=int, default=DEFAULT_FEATURE.layer)
        p.add_argument("--pool", default=DEFAULT_FEATURE.pool)
        p.add_argument("--feature-from", type=Path,
                       help="json with the feature spec: the selection's chosen.json (a 'features' list, "
                       "concatenated), or layer and pool at top level or under 'feature'; overrides --layer/--pool")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    return p


def _geometry_cache_arg(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--geometry-cache", type=Path, help="geometry cache directory (default: the feature cache)")
    return p


def _geometry_design_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--geometry-fit-on", choices=GEOMETRY_DESIGNS, default=GEOMETRY_FIT_ON,
                   help=f"geometry baseline design (default {GEOMETRY_FIT_ON}, the one chosen on validation)")


def _embed(args) -> str:
    geometry = args.geometry_from or args.feature_from.parent / f"{GEOMETRY_CHOICE}.json"
    fit_on = geometry_design(geometry, required=args.geometry_from is not None)
    return run_embed(args.rollouts, read_chosen(args.feature_from), args.out, _cache(args), **_run(args),
                     geometry_fit_on=fit_on)


def run_deadline(rollouts: Path, feature: Feature, out: Path, cache: Path, workers: int, n_boot: int,
                 seed: int) -> str:
    """The STL deadline step (deadline.py): P(success) and P(finish by T) at several elapsed times, per tier."""
    res = deadline_step.evaluate(rollouts, feature, cache, workers, n_boot, seed)
    return write_result(out, "deadline", res, deadline_step.render(res))


def run_generalization(rollouts: Path, multi: Path, feature: Feature, out: Path, caches: list[Path], workers: int,
                       n_boot: int, seed: int, perturbed: Path | None = None) -> str:
    """The cross-suite step (generalization.py): the deadline probes on held-out LIBERO suites, and on their
    perturbed test scenes when the perturbed_suites records are given."""
    res = generalization_step.evaluate(rollouts, multi, feature, caches, workers, n_boot, seed, perturbed=perturbed)
    return write_result(out, "generalization", res, generalization_step.render(res))


def _cache(args) -> Path:
    return args.cache or default_cache(args.rollouts)


def _run(args) -> dict:
    return dict(workers=args.workers, n_boot=args.n_boot, seed=args.seed)


COMMANDS = {
    "select": lambda a: run_select(a.rollouts, a.out, _cache(a), a.geometry_cache or _cache(a), **_run(a)),
    "spread": lambda a: run_spread(a.rollouts, a.out, a.n_boot, a.seed),
    "table": lambda a: run_table(a.rollouts, _feature(a), a.out, _cache(a), a.geometry_cache or _cache(a), **_run(a),
                                 geometry_fit_on=a.geometry_fit_on),
    "distribution": lambda a: run_distribution(a.rollouts, _feature(a), a.out, _cache(a), **_run(a)),
    "transfer": lambda a: run_transfer(a.rollouts, _feature(a), a.out, _cache(a), a.geometry_cache or _cache(a),
                                       **_run(a), geometry_fit_on=a.geometry_fit_on),
    "curve": lambda a: run_curve(a.rollouts, _feature(a), a.out, _cache(a), sizes=a.sizes, n_draws=a.n_draws,
                                 **_run(a)),
    "chunking": lambda a: run_chunking(
        a.rollouts, a.chunk_rollouts, _feature(a), a.out, _cache(a), a.chunk_cache or default_cache(a.chunk_rollouts),
        a.latency_ms if a.latency_ms is not None else latency_ms_from(a.latency), a.latency, **_run(a)),
    "embed": _embed,
    "deadline": lambda a: run_deadline(a.rollouts, read_chosen(a.feature_from), a.out, _cache(a), **_run(a)),
    "generalization": lambda a: run_generalization(
        a.rollouts, a.multi_rollouts, read_chosen(a.feature_from), a.out,
        [_cache(a), a.multi_cache or default_cache(a.multi_rollouts),
         (a.perturbed_cache or default_cache(a.perturbed)) if a.perturbed else None],
        perturbed=a.perturbed, **_run(a)),
    "sweep": lambda a: run_l1_sweep(a.rollouts, a.out, _cache(a), a.workers),
    "ablation": lambda a: run_loss_ablation(a.rollouts, read_chosen(a.feature_from), a.out, _cache(a), **_run(a)),
    "mlp": lambda a: run_mlp_probe(a.rollouts, read_chosen(a.feature_from), a.loss_ablation, a.out, _cache(a), **_run(a)),
    "hist": lambda a: run_hist(a.rollouts, a.out, a.split, a.bin_width),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m time_probe.analysis")
    sub = ap.add_subparsers(dest="command", required=True)
    al = _step(sub, "all", "every table and figure of the results report, with one feature spec",
               "results directory (one subdirectory per step)", feature=False)
    al.add_argument("--jobs", type=Path, help="collection manifest for the bulk report (default: <rollouts>/../jobs.jsonl)")
    al.add_argument("--skip-select", action="store_true",
                    help="skip the selection (layer x pooling sweep, about an hour on the bulk data, and the geometry "
                    "design) and read the feature spec from --feature-from")
    al.add_argument("--feature-from", type=Path,
                    help="feature spec json with --skip-select (default: <out>/selection/chosen.json)")
    al.add_argument("--chunking", type=Path, help="directory of the chunking records (horizons 5, 25, 50; "
                    "default: <rollouts>/../../chunking/rollouts, skipped if it holds no records)")
    al.add_argument("--skip-chunking", action="store_true", help="skip the chunking step")
    al.add_argument("--pilots", type=Path, nargs="+", help="pilot record directories, each summarised into "
                    "<out>/<its parent's name> (default: every <rollouts>/../../pilot*/rollouts)")
    al.add_argument("--skip-pilots", action="store_true", help="skip the pilot reports")
    al.add_argument("--latency", type=Path, help="latency json from scripts/latency.py for the chunking step "
                    "(default: <out>/latency/latency.json)")
    al.add_argument("--chunk-cache", type=Path, help="feature cache of the chunking records "
                    "(default: cache/features/<dataset>)")
    _geometry_cache_arg(al)
    _geometry_cache_arg(_step(
        sub, "select", "on validation scenes: the layer x pooling sweep (writes the chosen feature spec) and the "
        "geometry baseline's design", "directory for sweep.csv, selection.json, chosen.json and "
        "geometry_baseline.json/.md (the selection rollouts' features are cached in <cache>/fit_val/, the chosen "
        "features in <cache>)", feature=False))
    _step(sub, "spread", "task-time spread across scenes and across noise seeds (metadata only)",
          "directory for spread.json and spread.md", feature=False)
    for name, help, out_help in (
        ("table", "tier-1 table: probe, baselines, controls, noise floor, success claim",
         "directory for tier1_table.json and tier1_table.md"),
        ("transfer", "tier-2 and tier-3 tables: the tier-1 predictors scored with no retraining",
         "directory for tier{2,3}_table.json and .md"),
    ):
        _geometry_design_arg(_geometry_cache_arg(_step(sub, name, help, out_help)))
    _step(sub, "distribution", "coverage, CRPS and NLL per tier for the softmax and quantile distribution probes",
          "directory for distribution.json and distribution.md")
    cu = _step(sub, "curve", "data-needed curve: tier-1 error against training scenes per task",
               "directory for curve.json, curve.md and curve.png")
    cu.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="training scenes per task")
    cu.add_argument("--n-draws", type=int, default=N_DRAWS, help="random training subsets per size")
    ch = _step(sub, "chunking", "action-chunking experiment: per-horizon policy measurements and the horizon-10 "
               "probe scored at every horizon; table, figure and the horizon-1 criterion",
               "directory for chunking.json, chunking.md, chunking.png")
    ch.add_argument("chunk_rollouts", type=Path, help="directory of the chunking records (horizons 5, 25, 50)")
    latency = ch.add_mutually_exclusive_group(required=True)
    latency.add_argument("--latency", type=Path, help="json with latency_ms, as scripts/latency.py writes it")
    latency.add_argument("--latency-ms", type=float, help="median inference latency, compilation on, in ms")
    ch.add_argument("--chunk-cache", type=Path, help="feature cache of the chunking records (default: cache/features/<dataset>)")
    em = _step(sub, "embed", "layer-0 input (embed) on the layer-0 set: pooling chosen on validation, tier-1 and tier-2 "
               "tables and distribution probes next to the chosen VLM feature, with paired differences (not in `all`)",
               "directory for pooling, tier1_table, tier2_table and distribution (.json and .md; default results/embed; "
               f"the layer-0 set's features and geometry are cached in <cache>/{EMBED_CACHE}/)", feature=False,
               out_default=Path("results/embed"))
    em.add_argument("--feature-from", type=Path, default=Path("results/selection/chosen.json"),
                    help="the chosen VLM feature to compare against (default results/selection/chosen.json)")
    em.add_argument("--geometry-from", type=Path, help="the geometry baseline design chosen on validation "
                    f"(default: {GEOMETRY_CHOICE}.json next to --feature-from; design {GEOMETRY_FIT_ON} if absent)")
    for name, help in (
        ("deadline", "STL deadline F[0,T]: survival and cure probes fitted with failed rollouts, against the "
         "success-only softmax probe and the task rate, per tier (not in `all`)"),
        ("generalization", "the deadline probes on libero_spatial, libero_goal and libero_10 test scenes, trained "
         "with and without each suite (needs the multisuite records; not in `all`)"),
    ):
        p = _step(sub, name, help, f"directory for {name}.json and {name}.md (default results/{name})",
                  feature=False, out_default=Path(f"results/{name}"))
        p.add_argument("--feature-from", type=Path, default=Path("results/selection/chosen.json"),
                       help="feature spec json (default results/selection/chosen.json)")
        p.set_defaults(n_boot=1000)  # the committed results/deadline and results/generalization use 1000
        if name == "generalization":
            p.add_argument("multi_rollouts", type=Path, help="directory of the multisuite records")
            p.add_argument("--multi-cache", type=Path, help="feature cache of the multisuite records "
                           "(default: cache/features/<dataset>)")
            p.add_argument("--perturbed", type=Path, help="directory of the perturbed_suites records: adds the "
                           "with_perturbed and leave_out_perturbed training sets and the perturbed test scenes")
            p.add_argument("--perturbed-cache", type=Path, help="feature cache of the perturbed_suites records "
                           "(default: cache/features/<dataset>)")
    _step(sub, "sweep", "layer x pooling sweep of the L1 point probe on validation scenes: MAE over all inference steps "
          "and at t = 0 (chooses nothing; not in `all`)", "directory for sweep_l1.csv, .json, .md and .png (default "
          "results/selection; the features are cached in <cache>/fit_val/)", feature=False,
          out_default=Path("results/selection"))
    ab = _step(sub, "ablation", "training-loss ablation of the point probe: initial and online predictions weighted "
               "differently, beta chosen on validation, every variant on tiers 1 to 3 (not in `all`)",
               "directory for val.csv/.json/.md/.png and tier{1,2,3}.json/.md (default results/loss_ablation)",
               feature=False, out_default=Path("results/loss_ablation"))
    ab.add_argument("--feature-from", type=Path, default=Path("results/selection/chosen.json"),
                    help="the feature spec of every variant (default results/selection/chosen.json)")
    ml = _step(sub, "mlp", "the MLP probe next to the linear probe under the five training losses of the ablation "
               "(hours on CPU; not in `all`)",
               "directory for val.csv/.json/.md/.png and tier{1,2,3}.json/.md (default results/mlp)",
               feature=False, out_default=Path("results/mlp"))
    ml.add_argument("--feature-from", type=Path, default=Path("results/selection/chosen.json"),
                    help="the feature spec of every variant (default results/selection/chosen.json)")
    ml.add_argument("--loss-ablation", type=Path, default=Path("results/loss_ablation"),
                    help="the loss ablation's results; the linear rows must equal them (default results/loss_ablation)")
    hi = sub.add_parser("hist", help="histogram of one split's task times, pooled and per task (metadata only; not in `all`)")
    hi.add_argument("rollouts", type=Path, help="directory of rollout records")
    hi.add_argument("--out", type=Path, default=Path("results/hist"),
                    help="directory for <split>_task_time.json, .md and .png (default results/hist)")
    hi.add_argument("--split", default="fit", choices=("fit", "val", "tier1", "tier2", "tier3"))
    hi.add_argument("--bin-width", type=float, default=BIN_WIDTH, help=f"control steps per bin (default {BIN_WIDTH})")
    args = ap.parse_args(argv)

    if args.command == "all":
        run_all(args)
    else:
        print(COMMANDS[args.command](args))


if __name__ == "__main__":
    main()
