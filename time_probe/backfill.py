"""Add `embed` to the records of the layer-0 set, replaying each through the policy (issue #17).

The layer-0 set (`selection.layer0_rollout_ids`, sorted) is split into N shards by position:
shard k holds the records at positions k, k + N, k + 2N, ... Run one shard per free GPU into the
same records directory. `--limit L` attempts only the shard's first L records, for a trial.

Each record goes through `rollout.backfill_embed`: a record that already holds `embed` is skipped
(so a stopped run resumes with the same command); otherwise it is filled only if the replayed VLM
activations match the stored ones, and rejected, untouched, if not. Progress is printed per
record. The run's summary (counts, rejections and every replayed record's deviation, inference
steps, times) is written to `<records>/backfill_embed/shard<k>of<N>_<start>.json`; nothing that
lists the records reads that subdirectory. The exit status is 1 if any record was rejected or
failed.

`scripts/backfill_embed.py` runs `main` with the real policy, loaded once and only when a record
needs it; everything else here runs on CPU, so tests drive `main` with a fake extractor.

  CUDA_VISIBLE_DEVICES=0 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --limit 3
  CUDA_VISIBLE_DEVICES=0 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --shard 0 --of 2
  CUDA_VISIBLE_DEVICES=1 scripts/libero_python.sh scripts/backfill_embed.py data/bulk/rollouts --shard 1 --of 2
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from .analysis.selection import layer0_rollout_ids
from .rollout import REEXTRACT_ATOL, REEXTRACT_RTOL, Extractor, backfill_embed

log = logging.getLogger(__name__)

# suite -> extractor; the real one loads the policy (scripts/backfill_embed.py).
ExtractorLoader = Callable[[str], Extractor]

SUMMARY_DIR = "backfill_embed"  # a subdirectory: the records directory's own `*.json` are records only
DEVIATION_UNIT = (
    f"largest |re-extracted vlm - stored vlm| over a record's elements, in units of the re-extraction "
    f"tolerance atol + rtol * |stored| (atol {REEXTRACT_ATOL:g}, rtol {REEXTRACT_RTOL:g}; float16 rounding); "
    f"<= 1 passes and the record is filled, > 1 rejects it")


class PolicyLoadError(RuntimeError):
    """Loading the extractor failed: stop the run rather than fail every record."""


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", type=Path, help="records directory, e.g. data/bulk/rollouts")
    ap.add_argument("--shard", type=int, default=0, metavar="K", help="this shard's index, 0 <= K < N (default 0)")
    ap.add_argument("--of", type=int, default=1, dest="n_shards", metavar="N", help="number of shards (default 1)")
    ap.add_argument("--limit", type=int, default=None, help="attempt only the first LIMIT records of the shard")
    return ap


def shard_ids(ids: Sequence[str], shard: int, n_shards: int) -> list[str]:
    """Shard `shard` of `n_shards`: the ids at positions shard, shard + N, shard + 2N, ..."""
    return list(ids[shard::n_shards])


def summary_path(records: Path, shard: int, n_shards: int, start: datetime) -> Path:
    """`<records>/backfill_embed/shard<k>of<N>_<start>.json`, never one that exists already."""
    stem = f"shard{shard}of{n_shards}_{start:%Y%m%dT%H%M%S}"
    path, n = records / SUMMARY_DIR / f"{stem}.json", 1
    while path.exists():
        path, n = records / SUMMARY_DIR / f"{stem}-{n}.json", n + 1
    return path


def _load_on_first_call(load_extractor: ExtractorLoader, suite: str) -> Extractor:
    """An extractor that loads the real one at its first call, so a finished shard needs no GPU."""
    loaded: list[Extractor] = []

    def extract(meta, images, state):
        if not loaded:
            try:
                loaded.append(load_extractor(suite))
            except Exception as e:
                raise PolicyLoadError(f"loading the extractor for {suite} failed: {e!r}") from e
        return loaded[0](meta, images, state)

    return extract


def main(argv: Sequence[str] | None, load_extractor: ExtractorLoader) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    if not 0 <= args.shard < args.n_shards:
        ap.error(f"--shard must be in 0..{args.n_shards - 1} for --of {args.n_shards}")
    start, t0 = datetime.now().astimezone(), time.monotonic()
    layer0 = layer0_rollout_ids(args.records)
    ids = shard_ids(layer0, args.shard, args.n_shards)[: args.limit]
    inference_steps_of = {rid: json.loads((args.records / f"{rid}.json").read_text())["inference_calls"] for rid in ids}
    print(f"layer-0 set: {len(layer0)} records; shard {args.shard} of {args.n_shards}"
          f"{'' if args.limit is None else f', limit {args.limit}'}: {len(ids)} records, "
          f"{sum(inference_steps_of.values())} inference steps", flush=True)
    # The layer-0 set is main-dataset rollouts, all of one suite.
    extract = None
    if ids:
        suite = json.loads((args.records / f"{ids[0]}.json").read_text())["suite"]
        extract = _load_on_first_call(load_extractor, suite)

    filled = skipped = steps = 0
    rejected: dict[str, float] = {}
    errors: dict[str, str] = {}
    deviations: dict[str, float] = {}
    for i, rid in enumerate(ids, 1):  # one record at a time, to report each
        try:
            result = backfill_embed(args.records, [rid], extract)
        except PolicyLoadError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad record must not stop the shard
            log.exception("backfill failed on %s", rid)
            errors[rid] = repr(e)
            outcome = f"ERROR {e!r}"
        else:
            filled, skipped = filled + result.filled, skipped + result.skipped
            rejected.update(result.rejected)
            if result.skipped:
                outcome = "skipped (already has embed)"
            else:
                deviations[rid] = result.max_deviation
                steps += inference_steps_of[rid]
                outcome = f"{'rejected' if result.rejected else 'filled'} deviation={result.max_deviation:.3g}"
        elapsed = time.monotonic() - t0
        print(f"[{i}/{len(ids)}] {rid} {outcome} K={inference_steps_of[rid]} "
              f"elapsed={elapsed / 60:.1f}min eta={elapsed / i * (len(ids) - i) / 60:.1f}min", flush=True)

    summary = {
        "feature": "embed",
        "records_dir": str(args.records),
        "layer0_set_size": len(layer0),
        "shard": args.shard,
        "n_shards": args.n_shards,
        "limit": args.limit,
        "attempted": len(ids),
        "filled": filled,
        "skipped": skipped,  # already held embed
        "n_rejected": len(rejected),
        "rejected": rejected,  # rollout id -> deviation; left untouched
        "errors": errors,  # rollout id -> exception; left untouched
        "max_deviation": max(deviations.values(), default=0.0),
        "deviation_unit": DEVIATION_UNIT,
        "inference_steps": steps,  # replayed through the policy (filled and rejected records)
        "inference_steps_attempted": sum(inference_steps_of.values()),
        "started": start.isoformat(timespec="seconds"),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_s": round(time.monotonic() - t0, 1),
        "deviations": deviations,  # every replayed record, same unit
        "ids_attempted": ids,
    }
    path = summary_path(args.records, args.shard, args.n_shards, start)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"done: {filled} filled, {skipped} skipped, {len(rejected)} rejected, {len(errors)} errors; "
          f"max deviation {summary['max_deviation']:.3g} x tolerance (<= 1 passes); "
          f"{steps} inference steps in {summary['wall_s'] / 60:.1f} min; summary {path}", flush=True)
    for rid, d in rejected.items():
        print(f"  rejected {rid}: deviation {d:.3g} x tolerance", flush=True)
    for rid, e in errors.items():
        print(f"  error {rid}: {e}", flush=True)
    return 1 if rejected or errors else 0
