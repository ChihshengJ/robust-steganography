"""Run the payload grid (ARR October revision): every cell, stage by stage.

A cell is one task x one model setup x one frame size F. Detection and recovery
texts are generated separately (REVISION_PLAN_ARR_OCT.md §1 "Runs"):

    detection  SG: 2 G x 2 writers x 4 F = 16 cells   (G on OpenRouter, per call)
               LR: 2 writers x 4 F        =  8 cells
    recovery   SG: pinned G x DeepSeek V4.1 Flash x 4 F = 4 cells
               LR: DeepSeek V4.1 Flash x 4 F           = 4 cells

Stages, in order (each resumable; rerun a stage to retry what failed):

    generate  Phase 1 stegotexts on N_INPUTS[track] inputs per cell (API; recovery
              SG needs the pinned G server at LOCAL_BASE_URL, serving LOCAL_MODEL)
    select    per task: recovery keeps the first 30 inputs that encoded in every
              cell of both tracks (frozen once written); detection takes those
              30, then the next shared ones, up to 100 (select_inputs)
    gcache    the receiver's G(x) per selected input, recovery SG  (pinned G server,
              freshly restarted; checks it reproduces the encode-time G)
    gverify   G regenerated once more, recovery SG; logs agreement with the cache
              and the encode-time G, cache unchanged  (pinned G server, restarted)
    normal    length-matched normal generations, detection cells   (API)
    attack    Phase 3 on the recovery cells                        (API)
    decode    Phase 4a/4b on the recovery cells                    (API; reads the
              gcache output, so SG needs the G server only without it)
    analyze   steganalysis + quality (detection; the paid judges on the first
              JUDGE_PAIRS inputs per cell, the LLM-judge detector only with
              --llm-judge), recovery CSV and capacity table (recovery)

Cells of a stage run in parallel (--parallel), each logging to
data/experiments/logs/payload_grid/{stage}/{cell}.log.

The pinned G server is needed only from recovery SG's generate to gverify:
restart it before gcache and before gverify, so the three are independent
sessions, then shut it down; attacks and decoding follow without it.

The Discop baseline runs from scripts/baselines_syncpool.sh on its own prompts.

Usage:
    python -m experiments.payload_grid generate --dry-run
    python -m experiments.payload_grid generate --track detection --parallel 24
    python -m experiments.payload_grid select
    python -m experiments.payload_grid all --systems litreview
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from experiments.utils.configs import config_tag
from experiments.utils.io import TRACKS
from experiments.utils.system_factory import LOCAL_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SYSTEMS = ("story", "litreview")
GRID_F = (8, 16, 24, 32)
# Inputs generated per cell (spares for failures) and kept by select, per track
# (decided 10-03: detection 100 for the held-out tests; recovery stays at 30).
N_INPUTS = {"detection": 110, "recovery": 40}
N_KEEP = {"detection": 100, "recovery": 30}
# Inputs per cell the paid judges (quality, LLM-judge detector) see (plan §7).
JUDGE_PAIRS = 30
LITREVIEW_INDICES = "litreview_indices_min80.json"
# Detection SG premises: ids 0-39 are the camera-ready ones (so recovery's
# inputs are among them), 40+ new ones from five model families
# (experiments.utils.detection_premises). Recovery SG keeps story_prompts.json.
DETECTION_STORY_PROMPTS = "story_prompts_detection.json"

# provider:model
WRITERS = ("openai:gpt-6-sol", "openrouter:deepseek/deepseek-v4.1-flash")
DETECTION_GENERATORS = ("openrouter:qwen/qwen3.5-9b", "openrouter:google/gemma-4-31b-it")
RECOVERY_WRITER = "openrouter:deepseek/deepseek-v4.1-flash"
RECOVERY_GENERATOR = "local"  # the pinned server: LOCAL_BASE_URL serving LOCAL_MODEL

STAGES = ("generate", "select", "gcache", "gverify", "normal", "attack", "decode", "analyze")


def _split(spec: str) -> tuple[str, str]:
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"expected provider:model, got {spec!r}")
    return provider, model


@dataclass(frozen=True)
class Cell:
    track: str
    system: str
    F: int
    writer: tuple[str, str]
    generator: tuple[str, str] | None  # SG only

    @property
    def subdir(self) -> str:
        """The dir phase1_generate writes this cell to (--track/--capacity plus
        the configuration tag)."""
        config = {
            "synth_model": self.writer[1],
            "generator_model": self.generator[1] if self.generator else None,
        }
        return f"{self.track}/{self.system}_cap{self.F}_{config_tag(self.system, config)}"

    @property
    def name(self) -> str:
        return self.subdir.replace("/", "__")


def grid_cells(args) -> list[Cell]:
    cells = []
    for system in args.systems:
        for F in args.F:
            if "detection" in args.tracks:
                for w in args.writers:
                    gens = args.detection_generators if system == "story" else [None]
                    for g in gens:
                        cells.append(Cell("detection", system, F, _split(w), g and _split(g)))
            if "recovery" in args.tracks:
                g = ("local", LOCAL_MODEL) if system == "story" else None
                cells.append(Cell("recovery", system, F, _split(args.recovery_writer), g))
    return cells


# ---------------------------------------------------------------------------
# Commands per stage
# ---------------------------------------------------------------------------

PY = [sys.executable, "-m"]


def generate_cmd(cell: Cell, args) -> list[str]:
    cmd = PY + [
        "experiments.phase1_generation.phase1_generate",
        "--system", cell.system,
        "--capacity", str(cell.F),
        "--track", cell.track,
        "--data-dir", str(args.data_dir),
        "--limit", str(args.n_inputs or N_INPUTS[cell.track]),
        "--synth-provider", cell.writer[0],
        "--synth-model", cell.writer[1],
    ]  # fmt: skip
    if cell.system == "litreview":
        cmd += ["--litreview-indices", args.litreview_indices]
    if cell.system == "story" and cell.track == "detection":
        cmd += ["--story-prompts", args.detection_story_prompts]
    if cell.generator is not None:
        # Phase 1 runs a hosted G with reasoning off, as the pinned server does.
        provider, model = cell.generator
        cmd += ["--generator-provider", provider, "--generator-model", model]
    return cmd


def select_cmds(system: str, cells: list[Cell], args) -> list[list[str]]:
    """Recovery first (kept if already selected), then detection, which starts
    from recovery's inputs."""
    rec = [c.subdir for c in cells if c.track == "recovery"]
    det = [c.subdir for c in cells if c.track == "detection"]
    common = [
        "experiments.phase1_generation.select_inputs",
        "--system", system,
        "--data-dir", str(args.data_dir),
    ]  # fmt: skip
    return [
        PY + common + [
            "--n", str(N_KEEP["recovery"]),
            "--dirs", *rec,
            "--also-require", *det,
            "--keep-existing",
        ],
        PY + common + [
            "--n", str(args.n_keep or N_KEEP["detection"]),
            "--dirs", *det,
            "--prefix-from", rec[0],
        ],
    ]  # fmt: skip


def normal_cmd(system: str, cells: list[Cell], args) -> list[str]:
    return PY + [
        "experiments.phase1_generation.phase1_normal",
        "--system", system,
        "--data-dir", str(args.data_dir),
        "--workers", str(args.workers),
        "--dirs", *[c.subdir for c in cells],
    ]  # fmt: skip


def attack_cmd(cell: Cell, args) -> list[str]:
    return PY + [
        "experiments.phase3_attacks",
        "--system", cell.system,
        "--subdir", cell.subdir,
        "--data-dir", str(args.data_dir),
        "--n-stegos", str(N_KEEP["recovery"]),
        "--max-workers", str(args.workers),
    ]  # fmt: skip


def gcache_cmd(cell: Cell, args, flag: str = "--g-cache-only") -> list[str]:
    return PY + [
        "experiments.phase4_decode.phase4a_decode",
        "--system", cell.system,
        "--subdir", cell.subdir,
        "--data-dir", str(args.data_dir),
        flag,
    ]  # fmt: skip


def decode_cmds(cell: Cell, args) -> list[list[str]]:
    common = ["--system", cell.system, "--subdir", cell.subdir, "--data-dir", str(args.data_dir)]
    return [
        PY + ["experiments.phase4_decode.phase4a_decode", *common],
        PY + ["experiments.phase4_decode.phase4b_attack_metrics", *common],
    ]


def analyze_cmds(args) -> list[list[str]]:
    d = ["--data-dir", str(args.data_dir)]
    systems = ["--systems", ",".join(args.systems)]
    cmds = []
    if "detection" in args.tracks:
        cmds += [
            PY + ["experiments.phase2_metrics.phase2a_token_counts", *d, *systems],
            PY + ["experiments.phase2_metrics.phase2b_perplexity", *d, *systems],
        ]
        if not args.no_transformer:
            cmds.append(PY + ["experiments.phase2_metrics.phase2c_transformer", *d, *systems])
        cmds += [
            PY + ["experiments.phase2_metrics.phase2c_embeddings", *d, *systems],
        ]
        # The paid judges see only the first --judge-pairs inputs per cell (§7).
        cap = ["--max-pairs-per-cell", str(args.judge_pairs)]
        if args.llm_judge:
            cmds += [
                PY + ["experiments.phase2_metrics.phase2c_llm_judge", *d, *systems,
                      "--monitor", monitor, *cap]
                for monitor in ("uninformed", "informed")
            ]
        cmds += [
            PY + ["experiments.phase2_metrics.phase2c_summary", *d, *systems],
            PY + ["experiments.phase2_metrics.phase2f_quality_judge", *d, *systems, *cap],
        ]
    if "recovery" in args.tracks:
        cmds += [
            PY + [
                "experiments.phase4_decode.recovery_csv", *d,
                "--track", "recovery", "--runs", "all",
                "--out", str(args.data_dir / "phase4_decode" / "recovery" / "recovery_results.csv"),
            ],
            PY + [
                "experiments.phase2_metrics.phase2e_capacity_normalized", *d,
                "--track", "recovery",
                "--tex-out", str(args.data_dir / "phase2_metrics" / "recovery" / "capacity.tex"),
            ],
        ]  # fmt: skip
    return cmds


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_jobs(stage: str, jobs: list[tuple[str, list[list[str]]]], args) -> list[str]:
    """Run (name, [commands]) jobs, up to --parallel at once; a job's commands
    run in order and stop at the first failure. Returns the failed names."""
    log_dir = args.data_dir / "logs" / "payload_grid" / stage
    if args.dry_run:
        for name, cmds in jobs:
            for cmd in cmds:
                print(f"[{stage}] {name}: {' '.join(cmd[1:])}")
        return []
    log_dir.mkdir(parents=True, exist_ok=True)

    def _run(name: str, cmds: list[list[str]]) -> tuple[int, float]:
        t0 = time.time()
        with open(log_dir / f"{name}.log", "a", encoding="utf-8") as f:
            for cmd in cmds:
                f.write(f"\n$ {' '.join(cmd)}\n")
                f.flush()
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
                if rc:
                    return rc, time.time() - t0
        return 0, time.time() - t0

    failed = []
    log.info("[%s] %d jobs, %d at a time; logs in %s", stage, len(jobs), args.parallel, log_dir)
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {pool.submit(_run, name, cmds): name for name, cmds in jobs}
        for fut in as_completed(futures):
            name = futures[fut]
            rc, secs = fut.result()
            if rc:
                failed.append(name)
                log.warning("[%s] FAILED %s (exit %d, %.0fs); see %s.log", stage, name, rc, secs, name)
            else:
                log.info("[%s] done %s (%.0fs)", stage, name, secs)
    return failed


def run_stage(stage: str, args) -> list[str]:
    cells = grid_cells(args)
    rec = [c for c in cells if c.track == "recovery"]
    det = [c for c in cells if c.track == "detection"]
    if stage == "generate":
        return run_jobs(stage, [(c.name, [generate_cmd(c, args)]) for c in cells], args)
    if stage == "select":
        # Both tracks of a task, whatever --track says: recovery's inputs must
        # be encoded in the detection cells, and detection starts from them.
        full = argparse.Namespace(**{**vars(args), "tracks": list(TRACKS)})
        jobs = []
        for system in args.systems:
            sys_cells = [c for c in grid_cells(full) if c.system == system]
            jobs.append((system, select_cmds(system, sys_cells, args)))
        return run_jobs(stage, jobs, args)
    if stage in ("gcache", "gverify"):
        g_cells = [c for c in rec if c.generator and c.generator[0] == "local"]
        flag = "--g-cache-only" if stage == "gcache" else "--g-cache-verify"
        return run_jobs(stage, [(c.name, [gcache_cmd(c, args, flag)]) for c in g_cells], args)
    if stage == "normal":
        jobs = [
            (s, [normal_cmd(s, [c for c in det if c.system == s], args)])
            for s in args.systems
            if any(c.system == s for c in det)
        ]
        return run_jobs(stage, jobs, args)
    if stage == "attack":
        return run_jobs(stage, [(c.name, [attack_cmd(c, args)]) for c in rec], args)
    if stage == "decode":
        return run_jobs(stage, [(c.name, decode_cmds(c, args)) for c in rec], args)
    if stage == "analyze":
        # One after another: the steps read each other's outputs.
        return run_jobs(stage, [("analyze", analyze_cmds(args))], argparse.Namespace(**{**vars(args), "parallel": 1}))
    raise ValueError(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=[*STAGES, "all", "cells"],
                        help="A stage, 'all' (every stage in order), or 'cells' (list the grid).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--systems", type=lambda s: s.split(","), default=list(SYSTEMS))
    parser.add_argument("--track", dest="tracks", choices=[*TRACKS, "all"], default="all")
    parser.add_argument("--F", type=lambda s: [int(x) for x in s.split(",")], default=list(GRID_F),
                        help="Frame sizes (default 8,16,24,32).")
    parser.add_argument("--writers", type=lambda s: s.split(","), default=list(WRITERS),
                        help="Detection writers, provider:model, comma separated.")
    parser.add_argument("--detection-generators", type=lambda s: s.split(","),
                        default=list(DETECTION_GENERATORS),
                        help="Detection G models (SG), provider:model, comma separated.")
    parser.add_argument("--recovery-writer", default=RECOVERY_WRITER)
    parser.add_argument("--n-inputs", type=int, default=None,
                        help=f"generate: inputs per cell (default per track: {N_INPUTS}).")
    parser.add_argument("--n-keep", type=int, default=None,
                        help=f"select: detection inputs kept (default {N_KEEP['detection']}; "
                        f"recovery keeps {N_KEEP['recovery']}).")
    parser.add_argument("--litreview-indices", default=LITREVIEW_INDICES)
    parser.add_argument("--detection-story-prompts", default=DETECTION_STORY_PROMPTS)
    parser.add_argument("--parallel", type=int, default=6, help="Cells run at once (default 6).")
    parser.add_argument("--workers", type=int, default=8,
                        help="Threads inside a job (normal generation, attacks).")
    parser.add_argument("--llm-judge", action="store_true",
                        help="analyze: also run the LLM-judge detector, uninformed and "
                        "informed monitors (OPENROUTER_API_KEY).")
    parser.add_argument("--no-transformer", action="store_true",
                        help="analyze: skip the fine-tuned transformer (trained on a GPU "
                        "pod with scripts/runpod_transformer.sh; the summary reads its "
                        "pulled predictions).")
    parser.add_argument("--judge-pairs", type=int, default=JUDGE_PAIRS,
                        help="analyze: inputs per cell for the quality judges and the "
                        f"LLM-judge detector (default {JUDGE_PAIRS}; plan §7).")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands only.")
    args = parser.parse_args()  # fmt: skip
    args.tracks = list(TRACKS) if args.tracks == "all" else [args.tracks]

    if args.stage == "cells":
        for c in grid_cells(args):
            print(c.subdir)
        return

    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        failed = run_stage(stage, args)
        if failed:
            log.error("[%s] %d failed: %s. Fix and rerun the stage (it resumes).",
                      stage, len(failed), ", ".join(failed))
            sys.exit(1)
    log.info("done: %s", ", ".join(stages))


if __name__ == "__main__":
    main()
