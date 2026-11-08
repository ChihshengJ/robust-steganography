"""Pilot: does StorySlot's recovery hold up after a global paraphrase?

A small recovery-track run under the current SG prompts, before the full
recovery grid: writer DeepSeek V4.1 Flash on DeepSeek's API (the grid's
recovery writer), G = Qwen3.5-9B on OpenRouter (reasoning off, as for the
detection cells), F in {8, 32}, the first --n inputs that encode at every F.
Each stegotext gets --runs global paraphrases (GLM-5.3-Flash, the grid's
attacker) and is decoded clean and attacked by the grid's decoder (GPT-6-sol,
reasoning off, temperature 0).

The receiver's G is the encoder's: the decode-time G cache is filled from the
slots stored in the Phase 1 records (entries marked ``g_source: "encode"``),
so no pinned server is needed. This tests writer + attack + decoder only; G's
reproducibility was checked on the pinned server (10-02, 159/159).

Decoder calls, one per slot: n x (1 clean + runs) x sum(F); 400 by default.

Stages (each resumable; 'all' runs them in order):

    generate  Phase 1 stegotexts, --n + 2 inputs per F (spares for failures)
    select    the first --n inputs encoded at every F (select_inputs)
    attack    global paraphrase, --runs per stegotext
    gcache    the receiver's G cache from the encode-time slots
    decode    Phase 4a: clean and attacked
    report    bit accuracy and whole-message recovery per F and attack

Data and logs go under --data-dir (default data/experiments/pilots/sg_recovery).

Usage:
    python -m experiments.pilots.sg_recovery_pilot all --dry-run
    python -m experiments.pilots.sg_recovery_pilot all
    python -m experiments.pilots.sg_recovery_pilot report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import experiments.phase3_attacks as p3
from experiments.payload_grid import (
    PY,
    RECOVERY_WRITER,
    Cell,
    _split,
    generate_cmd,
    run_jobs,
)
from experiments.utils.attackers import ATTACKER_MODEL, ATTACKER_PROVIDER
from experiments.utils.io import append_jsonl, read_jsonl, read_stego_records
from experiments.utils.system_factory import make_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SYSTEM = "story"
GENERATOR = "openrouter:qwen/qwen3.5-9b"
ATTACKS = ("global_paraphrase",)
SHARED_PROMPTS = Path("data/experiments/prompts")
STAGES = ("generate", "select", "attack", "gcache", "decode", "report")


def pilot_cells(args) -> list[Cell]:
    return [
        Cell("recovery", SYSTEM, F, _split(args.writer), _split(args.generator))
        for F in args.F
    ]


def phase_dir(args, phase: str, cell: Cell) -> Path:
    return args.data_dir / phase / cell.subdir


def stage_generate(args, cells) -> list[str]:
    # Phase 1 reads {data-dir}/prompts: the grid's premises, messages, etc.
    prompts = args.data_dir / "prompts"
    if not args.dry_run and not prompts.exists():
        args.data_dir.mkdir(parents=True, exist_ok=True)
        prompts.symlink_to(SHARED_PROMPTS.resolve(), target_is_directory=True)
    gen_args = argparse.Namespace(
        data_dir=args.data_dir,
        n_inputs=args.n + 2,
        litreview_indices=None,
        detection_story_prompts=None,
    )
    jobs = [(c.name, [generate_cmd(c, gen_args)]) for c in cells]
    return run_jobs("generate", jobs, args)


def stage_select(args, cells) -> list[str]:
    cmd = PY + [
        "experiments.phase1_generation.select_inputs",
        "--system", SYSTEM,
        "--data-dir", str(args.data_dir),
        "--n", str(args.n),
        "--dirs", *[c.subdir for c in cells],
    ]  # fmt: skip
    return run_jobs("select", [("select", [cmd])], args)


def stage_attack(args, cells) -> list[str]:
    # Phase 3's plan reads ATTACK_CONFIGS when it runs: --runs runs per attack
    # (attack_filter below keeps the pilot's attacks; build_attacks needs
    # every label in the table).
    p3.ATTACK_CONFIGS = [{**cfg, "runs_per_stego": args.runs} for cfg in p3.ATTACK_CONFIGS]
    client = None if args.dry_run else make_client(ATTACKER_PROVIDER)
    failed = []
    for c in cells:
        out_dir = phase_dir(args, "phase3_attacks", c)
        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
        want = args.n * args.runs * len(ATTACKS)
        # A failed attack is retried on the next pass (Phase 3 resumes).
        for attempt in range(1 if args.dry_run else 3):
            p3.run_system(
                system=SYSTEM,
                client=client,
                phase1_dir=phase_dir(args, "phase1_texts", c),
                output_dir=out_dir,
                n_stegos=args.n,
                attack_filter=set(ATTACKS),
                dry_run=args.dry_run,
                max_workers=args.workers,
                attacker_model=ATTACKER_MODEL,
            )
            if args.dry_run:
                break
            have = len(read_jsonl(out_dir / f"{SYSTEM}_attacked.jsonl"))
            if have >= want:
                break
            log.warning("[%s] %d/%d attacked after pass %d", c.name, have, want, attempt + 1)
        else:
            failed.append(c.name)
    return failed


def stage_gcache(args, cells) -> list[str]:
    """The receiver's G cache in phase4a's format (build_g_cache), filled from
    the encode-time slots, so decoding makes no G call."""
    for c in cells:
        records = read_stego_records(phase_dir(args, "phase1_texts", c), SYSTEM)
        out_dir = phase_dir(args, "phase4_decode", c)
        cache_path = out_dir / f"{SYSTEM}_g_cache.jsonl"
        have = {r["source_id"] for r in read_jsonl(cache_path)}
        new = [r for r in records if r["id"] not in have]
        log.info("[%s] G cache: %d new, %d already there", c.name, len(new), len(have))
        if args.dry_run:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in new:
            config = r["metadata"]["config"]
            append_jsonl(
                cache_path,
                {
                    "source_id": r["id"],
                    "premise": r["system_state"]["premise"],
                    "n_slots": config["n_slots"],
                    "slot_margin": config.get("slot_margin", 0),
                    "slots": r["metadata"]["slots"],
                    "matches_encode": True,
                    "g_source": "encode",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
    return []


def stage_decode(args, cells) -> list[str]:
    jobs = [
        (
            c.name,
            [
                PY + [
                    "experiments.phase4_decode.phase4a_decode",
                    "--system", SYSTEM,
                    "--subdir", c.subdir,
                    "--data-dir", str(args.data_dir),
                    "--max-workers", str(args.workers),
                ]  # fmt: skip
            ],
        )
        for c in cells
    ]
    n_calls = args.n * (1 + args.runs * len(ATTACKS)) * sum(args.F)
    log.info("decode: about %d decoder calls (one per slot)", n_calls)
    return run_jobs("decode", jobs, args)


def stage_report(args, cells) -> list[str]:
    rows = []
    for c in cells:
        decoded = read_jsonl(phase_dir(args, "phase4_decode", c) / f"{SYSTEM}_decoded.jsonl")
        groups = defaultdict(list)
        for r in decoded:
            groups[r["attack_label"]].append(r)
        for label, rs in sorted(groups.items(), key=lambda kv: kv[0] != "no_attack"):
            ok = [r for r in rs if r.get("error") is None]
            rows.append(
                {
                    "F": c.F,
                    "attack": label,
                    "n": len(rs),
                    "errors": len(rs) - len(ok),
                    "bitwise_accuracy": float(np.mean([r["bitwise_accuracy"] for r in ok])) if ok else None,
                    "perfect_recovery": float(np.mean([r["perfect_recovery"] for r in ok])) if ok else None,
                    "imperfect_sources": sorted(r["source_id"] for r in ok if not r["perfect_recovery"]),
                }
            )
    if not rows:
        log.error("nothing decoded yet")
        return ["report"]
    print(f"\n{'F':>3}  {'attack':<18} {'n':>3} {'err':>3}  {'bits':>6}  {'whole msg':>9}")
    for r in rows:
        bits = "-" if r["bitwise_accuracy"] is None else f"{r['bitwise_accuracy']:.3f}"
        whole = "-" if r["perfect_recovery"] is None else f"{r['perfect_recovery']:.2f}"
        print(f"{r['F']:>3}  {r['attack']:<18} {r['n']:>3} {r['errors']:>3}  {bits:>6}  {whole:>9}")
    out = args.data_dir / "report.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwritten to {out}")
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/experiments/pilots/sg_recovery"))
    parser.add_argument("--F", type=lambda s: [int(x) for x in s.split(",")], default=[8, 32])
    parser.add_argument("--n", type=int, default=5, help="Inputs per F (default 5).")
    parser.add_argument("--runs", type=int, default=1, help="Paraphrases per stegotext (default 1).")
    parser.add_argument("--writer", default=RECOVERY_WRITER)
    parser.add_argument("--generator", default=GENERATOR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=4, help="Cells run at once.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()  # fmt: skip

    cells = pilot_cells(args)
    stages = STAGES if args.stage == "all" else (args.stage,)
    handlers = {
        "generate": stage_generate,
        "select": stage_select,
        "attack": stage_attack,
        "gcache": stage_gcache,
        "decode": stage_decode,
        "report": stage_report,
    }
    for stage in stages:
        if args.dry_run and stage == "report":
            continue
        failed = handlers[stage](args, cells)
        if failed:
            log.error("[%s] failed: %s. Fix and rerun the stage (it resumes).", stage, ", ".join(failed))
            sys.exit(1)


if __name__ == "__main__":
    main()
