"""Select the payload grid's shared inputs: the first N that encoded in every cell.

Phase 1 skips an input it cannot encode (an SG premise G gives too few slots,
an LR paper whose greedy walk fails; see ``{system}_failures.jsonl``), so cells
can lose different inputs. Every cell of a task within a track must use the
same N inputs, across F and across configurations, so an input that failed in
any cell is dropped everywhere and the next spare takes its place.

The two tracks select separately (REVISION_PLAN_ARR_OCT.md §1 Runs):

* recovery: the first 30 inputs that encoded in every cell of both tracks
  (``--also-require`` the detection cells). Selected once and then frozen
  (``--keep-existing``): the recovery texts, G cache and attacks hang on it.
* detection: recovery's 30 (``--prefix-from`` a recovery cell), then the first
  inputs *after* them that encoded in every detection cell, up to 100. Taking
  only later inputs keeps an input dropped from recovery dropped here too, even
  if a Phase 1 resume (which retries failures) has since encoded it, so the
  first 30 detection inputs are always recovery's.

Run after Phase 1 has written every cell, with more inputs than N (``--limit``).
Writes ``{system}_inputs.json`` into each ``--dirs`` cell; the readers of
Phase 1 records (normal generations, attacks, results) keep only those inputs.

Usage:
    # Recovery: intersect with the detection cells, write the recovery cells.
    python -m experiments.phase1_generation.select_inputs --system story --n 30 \\
        --dirs 'recovery/story_cap*' --also-require 'detection/story_cap*' \\
        --keep-existing
    # Detection: recovery's inputs first, then the next shared ones.
    python -m experiments.phase1_generation.select_inputs --system story --n 100 \\
        --dirs 'detection/story_cap*' \\
        --prefix-from recovery/story_cap8_syn-deepseek-v4.1-flash_gen-qwen3.5-9b-ud-q8-k-xl.gguf
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiments.phase1_generation.phase1_normal import find_stego_dirs
from experiments.utils.io import inputs_path, read_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def encoded_inputs(stego_dir: Path, system: str) -> set[int]:
    """prompt_idx of every stegotext the cell holds."""
    return {
        r["prompt_idx"]
        for r in read_jsonl(stego_dir / f"{system}_stego.jsonl")
        if r.get("prompt_idx") is not None
    }


def failed_inputs(stego_dir: Path, system: str) -> list[int]:
    path = stego_dir / f"{system}_failures.jsonl"
    return sorted({r["prompt_idx"] for r in read_jsonl(path)}) if path.exists() else []


def select(per_dir: dict[Path, set[int]], n: int, prefix: list[int] | None = None) -> list[int]:
    """The first n inputs, by prompt_idx, present in every cell. With a prefix:
    the prefix (which must be present in every cell), then the first shared
    inputs after its last one."""
    common = set.intersection(*per_dir.values())
    if not prefix:
        return sorted(common)[:n]
    missing = sorted(set(prefix) - common)
    if missing:
        sys.exit(f"prefix inputs missing from some cell: {missing}")
    rest = sorted(i for i in common if i > max(prefix))
    return sorted(prefix) + rest[: n - len(prefix)]


def existing_selection(dirs: list[Path], system: str) -> list[int] | None:
    """The selection every cell already holds, or None if any cell has none.
    Cells holding different selections are an error."""
    paths = [inputs_path(d, system) for d in dirs]
    if not all(p.exists() for p in paths):
        return None
    selections = {tuple(json.loads(p.read_text())["prompt_idx"]) for p in paths}
    if len(selections) > 1:
        sys.exit(f"cells hold {len(selections)} different selections; fix by hand")
    return list(selections.pop())


def find_cells(root: Path, system: str, patterns: list[str]) -> list[Path]:
    """The cells matching the patterns; each pattern must match one at least,
    or a cell not generated yet (or misnamed) would silently drop out."""
    unmatched = [p for p in patterns if not find_stego_dirs(root, system, [p])]
    if unmatched:
        sys.exit(f"no {system}_stego.jsonl under {root} for: " + ", ".join(unmatched))
    return find_stego_dirs(root, system, patterns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, choices=["story", "litreview"])
    ap.add_argument(
        "--dirs",
        nargs="+",
        required=True,
        help="Glob patterns under phase1_texts/: the cells to select for (and write).",
    )
    ap.add_argument(
        "--also-require",
        nargs="+",
        default=[],
        help="Glob patterns of further cells the selected inputs must have encoded "
        "in; they are not written.",
    )
    ap.add_argument(
        "--prefix-from",
        default=None,
        help="A cell (under phase1_texts/) whose selected inputs lead this "
        "selection; the rest are the first shared inputs after them.",
    )
    ap.add_argument(
        "--keep-existing",
        action="store_true",
        help="If every --dirs cell already holds the same selection, keep it.",
    )
    ap.add_argument("--n", type=int, default=30, help="Inputs per cell (default 30).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/experiments"))
    ap.add_argument(
        "--dry-run", action="store_true", help="Report the selection; write nothing."
    )
    args = ap.parse_args()

    root = args.data_dir / "phase1_texts"
    dirs = find_cells(root, args.system, args.dirs)
    if args.keep_existing:
        kept = existing_selection(dirs, args.system)
        if kept is not None:
            log.info("kept the existing selection of %d inputs in %d cells", len(kept), len(dirs))
            return
    required = [d for d in find_cells(root, args.system, args.also_require) if d not in dirs]

    per_dir = {d: encoded_inputs(d, args.system) for d in dirs + required}
    for d, present in per_dir.items():
        log.info(
            "%s%s: %d encoded, failed %s",
            d.relative_to(root),
            " (required only)" if d in required else "",
            len(present),
            failed_inputs(d, args.system) or "none",
        )
    prefix = None
    if args.prefix_from:
        prefix_path = inputs_path(root / args.prefix_from, args.system)
        if not prefix_path.exists():
            sys.exit(f"no selection to start from: {prefix_path}")
        prefix = json.loads(prefix_path.read_text())["prompt_idx"]
        log.info("starting from the %d inputs of %s", len(prefix), args.prefix_from)
    selected = select(per_dir, args.n, prefix)
    dropped = sorted(set.union(*per_dir.values()) - set(selected))
    dropped = [i for i in dropped if selected and i < selected[-1]]
    log.info(
        "selected %d inputs; dropped before the last one: %s", len(selected), dropped
    )
    if len(selected) < args.n:
        sys.exit(
            f"only {len(selected)} inputs encoded in all {len(per_dir)} cells, need "
            f"{args.n}. Rerun Phase 1 on these cells with a higher --limit (it "
            "resumes), then select again."
        )
    if args.dry_run:
        return

    selection = {
        "system": args.system,
        "prompt_idx": selected,
        "n": args.n,
        "dropped": dropped,
        "prefix_from": args.prefix_from,
        "cells": [str(d.relative_to(root)) for d in dirs],
        "required_cells": [str(d.relative_to(root)) for d in required],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    for d in dirs:
        inputs_path(d, args.system).write_text(json.dumps(selection, indent=2))
    log.info("wrote %s to %d cells", inputs_path(".", args.system).name, len(dirs))


if __name__ == "__main__":
    main()
