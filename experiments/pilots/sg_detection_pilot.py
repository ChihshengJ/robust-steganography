"""Pilot: how detectable are StorySlot's stegotexts, and at what quality cost?

A small detection-track run under the current SG prompts, before the full
detection grid: the grid's three writers (GPT-6-sol, DeepSeek V4.1 Flash,
Grok 4.7), G = Qwen3.5-9B on OpenRouter (reasoning off; the grid's first
detection G), F in {8, 32}, the first --n detection premises that encode in
every cell. Each stegotext gets its length-matched normal generation
(phase1_normal), and the pairs go through the zero-shot monitors only:

    perplexity  GPT-2 Large conditioned on x, locally (MPS), then the
                perplexity-only logistic regression in phase2c_summary
    judge       Haiku 4.5, uninformed and informed (phase2c_llm_judge)
    quality     pairwise quality, Qwen3.7-Max + Mistral Medium 3.5 (phase2f)

The trained detectors (ModernBERT, embedding MLP) are left out: at a few dozen
pairs their numbers say nothing about the full grid.

Calls, at --n 10: 6 cells x 12 stegotexts, 60 normal generations, 240 judge
calls (2 monitors x 120 texts), 240 quality calls (60 pairs x 2 orders x 2
judges).

Stages (each resumable; 'all' runs them in order):

    generate  Phase 1 stegotexts, --n + 2 inputs per cell (spares for failures)
    select    the first --n inputs encoded in every cell (select_inputs)
    normal    length-matched normal generations (phase1_normal)
    metrics   perplexity, both LLM-judge monitors and the quality judges
    summary   phase2c_summary (adds the perplexity-only detector)
    report    AUC and paired accuracy per detector; quality net win rates

Data and logs go under --data-dir (default data/experiments/pilots/sg_detection).

Usage:
    python -m experiments.pilots.sg_detection_pilot all --dry-run
    python -m experiments.pilots.sg_detection_pilot all
    python -m experiments.pilots.sg_detection_pilot report
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path

from experiments.payload_grid import (
    DETECTION_STORY_PROMPTS,
    PY,
    WRITERS,
    Cell,
    _split,
    generate_cmd,
    normal_cmd,
    run_jobs,
)
from experiments.utils.io import read_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SYSTEM = "story"
GENERATOR = "openrouter:qwen/qwen3.5-9b"
SHARED_PROMPTS = Path("data/experiments/prompts")
STAGES = ("generate", "select", "normal", "metrics", "summary", "report")


def pilot_cells(args) -> list[Cell]:
    return [
        Cell("detection", SYSTEM, F, _split(w), _split(args.generator))
        for F in args.F
        for w in args.writers
    ]


def analyze_args(args) -> list[str]:
    return ["--data-dir", str(args.data_dir), "--systems", SYSTEM]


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
        detection_story_prompts=DETECTION_STORY_PROMPTS,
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


def stage_normal(args, cells) -> list[str]:
    return run_jobs("normal", [("normal", [normal_cmd(SYSTEM, cells, args)])], args)


def stage_metrics(args, cells) -> list[str]:
    a = analyze_args(args)
    m = "experiments.phase2_metrics."
    jobs = [
        ("perplexity", [PY + [m + "phase2b_perplexity", *a]]),
        *[
            (f"judge_{monitor}", [PY + [m + "phase2c_llm_judge", *a, "--monitor", monitor]])
            for monitor in ("uninformed", "informed")
        ],
        ("quality", [PY + [m + "phase2f_quality_judge", *a, "--frames", ",".join(map(str, args.F))]]),
    ]
    return run_jobs("metrics", jobs, args)


def stage_summary(args, cells) -> list[str]:
    cmd = PY + ["experiments.phase2_metrics.phase2c_summary", *analyze_args(args)]
    return run_jobs("summary", [("summary", [cmd])], args)


def _fmt(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _ci(block: dict, key: str) -> str:
    ci = block.get(key)
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def stage_report(args, cells) -> list[str]:
    metrics = args.data_dir / "phase2_metrics" / "detection"
    summary_path = metrics / "stegoanalysis" / f"summary_{SYSTEM}.json"
    quality_path = metrics / "quality" / f"quality_{SYSTEM}.json"
    if not summary_path.exists():
        log.error("no %s; run the summary stage", summary_path)
        return ["report"]
    summary = json.loads(summary_path.read_text())

    # Length matching: a length gap alone would separate the classes.
    ratios = [
        r["length_ratio"]
        for c in cells
        for r in read_jsonl(args.data_dir / "phase1_texts" / c.subdir / f"{SYSTEM}_normal.jsonl")
        if r.get("length_ratio") is not None
    ]
    print(f"\n{summary['n_texts']} texts in {len(summary['cells'])} cells")
    if ratios:
        print(
            f"normal/stego length ratio: median {statistics.median(ratios):.2f}, "
            f"range {min(ratios):.2f}-{max(ratios):.2f}"
        )

    Fs = [str(F) for F in args.F]
    print(f"\n{'detector':<52} {'split':<10} {'n':>4}  {'AUC [95% CI]':<20} {'paired':>6}  "
          + "  ".join(f"AUC F{F:<3}" for F in Fs))  # fmt: skip
    report: dict = {"detection": {}, "quality": {}}
    for det, by_split in summary["detectors"].items():
        for split, block in by_split.items():
            p = block["pooled"]
            by_F = [block["by_F"].get(F, {}).get("auc") for F in Fs]
            print(
                f"{det:<52} {split:<10} {p['n']:>4}  "
                f"{_fmt(p['auc']) + _ci(p, 'auc_ci'):<20} {_fmt(p.get('paired_accuracy')):>6}  "
                + "  ".join(f"{_fmt(a):<8}" for a in by_F)
            )
            report["detection"].setdefault(det, {})[split] = {
                "pooled": p,
                "by_F": block["by_F"],
                "by_config": {k: v.get("auc") for k, v in block["by_config"].items()},
            }

    if quality_path.exists():
        quality = json.loads(quality_path.read_text())
        print("\nquality: stegotext vs its normal generation, net win rate (win - loss)")
        rows = [*quality["judges"].items(), ("panel", quality["panel"])]
        for judge, crits in rows:
            for crit, block in crits.items():
                p = block["pooled"]
                if not p.get("n_pairs"):
                    continue
                print(
                    f"  {judge:<32} {crit:<17} n={p['n_pairs']:<3} "
                    f"net {p['net_win']:+.2f}{_ci(p, 'net_win_ci')}  p={p['net_win_p']:.3f}  "
                    f"(W {p['win']:.2f} / T {p['tie']:.2f} / L {p['loss']:.2f})"
                )
                report["quality"].setdefault(judge, {})[crit] = p
    else:
        log.warning("no %s; the quality judges have not run", quality_path)

    out = args.data_dir / "report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwritten to {out}")
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/experiments/pilots/sg_detection"))
    parser.add_argument("--F", type=lambda s: [int(x) for x in s.split(",")], default=[8, 32])
    parser.add_argument("--n", type=int, default=10, help="Inputs per cell (default 10).")
    parser.add_argument("--writers", type=lambda s: s.split(","), default=list(WRITERS))
    parser.add_argument("--generator", default=GENERATOR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=6, help="Jobs run at once.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()  # fmt: skip

    cells = pilot_cells(args)
    stages = STAGES if args.stage == "all" else (args.stage,)
    handlers = {
        "generate": stage_generate,
        "select": stage_select,
        "normal": stage_normal,
        "metrics": stage_metrics,
        "summary": stage_summary,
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
