"""Pilot: can story questions carry SG bits?

StorySlot v2 would carry each bit in the answer to a question about the story,
editing a writer's normal story only where its answer differs from the
message. That only stays close to normal text if, for a fixed premise, the
writer's normal stories answer each question, split roughly evenly between A
and B, and the questions vary independently. The questions come from one of:

- ``bank``: the universal bank (src/systems/config/story_question_bank.py), the
  same questions for every premise;
- ``g``: G's premise-specific questions (SLOT_QUESTION_PROMPT), asked for
  ``--n-questions`` per premise; StorySystem keeps the first F.

This pilot measures that on the normal stories the detection set already has
(16 per premise: 8 per writer), without generating any story. Per normal
story, the decoder answers every question in one call (A, B, or N when the
story gives no basis). A sample of stories is answered a second time to
measure how consistently the decoder answers.

Reports, per (premise, writer): the questions' answer rates and shares of A,
and the number of usable questions (answered in at least 75% of the stories,
share of A in [0.2, 0.8]), for each writer and for all writers at once (the
writer is arbitrary, so a question must suit any of them). For the first F
questions (G's order; the bank's ranked on the same data, so optimistic):
the information the answers give a monitor that knows the questions and the
writer's normal answer rates, sum over questions of KL(uniform || normal).

Usage:
    python -m experiments.pilots.sg_question_bank_pilot --questions bank --n-premises 20
    python -m experiments.pilots.sg_question_bank_pilot --questions g \
        --generator-model google/gemma-4-31b-it --n-premises 20
    python -m experiments.pilots.sg_question_bank_pilot --questions g --analyze-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.utils.io import append_jsonl, read_jsonl
from experiments.utils.stegoanalysis_common import load_detection_set
from experiments.utils.system_factory import (
    DECODER_MODEL,
    DECODER_PROVIDER,
    decoder_extra_body,
    make_client,
    no_reasoning_body,
)
from systems.config.story_prompts import SLOT_QUESTION_PROMPT
from systems.config.story_question_bank import QUESTION_BANK
from systems.core.story_gen import _parse_slots
from systems.utils.new_text import llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PILOT_DIR = Path("data/experiments/pilots")
SEED = 42
# A question is usable for a (premise, writer) when its stories answer it this
# often and the share of A among them lies in the band.
MIN_ANSWER_RATE = 0.75
BAND = (0.2, 0.8)
# Within-premise correlation above which two bank questions are reported.
MAX_ABS_CORR = 0.4
FRAMES = (8, 16, 24, 32)

ANSWER_PROMPT = """Read this story carefully.

Story premise: "{premise}"

---
{story}
---

Answer each question below about the story as written. For each, reply A or B
with the option that fits the story best. Reply N only if the story gives no
basis at all to choose (for example, it never shows the scene the question asks
about). "The main character" is the story's protagonist.

{questions}

Output ONLY a JSON object mapping each question id to "A", "B" or "N", e.g.
{{"{first_id}": "A", ...}}. No explanation, no code block."""


def out_dir(args) -> Path:
    if args.questions == "bank":
        return PILOT_DIR / "sg_question_bank"
    return PILOT_DIR / "sg_g_questions" / args.generator_model.split("/")[-1]


def format_questions(questions: list[dict]) -> str:
    return "\n".join(f'{q["id"]}: {q["question"]} (A) {q["A"]} (B) {q["B"]}' for q in questions)


def parse_answers(raw: str, questions: list[dict]) -> dict[str, str]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"no JSON object in {raw[:200]!r}")
    obj = json.loads(m.group(0))
    out = {}
    for q in questions:
        a = str(obj.get(q["id"], "")).strip().upper()[:1]
        out[q["id"]] = a if a in ("A", "B", "N") else "?"
    return out


def select_items(n_premises: int | None) -> list[dict]:
    items = [
        it
        for it in load_detection_set(Path("data/experiments"), "story")
        if it["label"] == 0
    ]
    premises = sorted({it["prompt_idx"] for it in items})
    if n_premises is not None:
        premises = sorted(random.Random(SEED).sample(premises, n_premises))
    keep = set(premises)
    return [it for it in items if it["prompt_idx"] in keep]


def g_questions(premise: str, model: str, n: int) -> tuple[list[dict], str]:
    """G's questions for a premise, as StorySystem would ask for them."""
    raw = llm(
        make_client("openrouter"),
        model,
        SLOT_QUESTION_PROMPT.format(n=n, premise=premise),
        temperature=0,
        top_p=1.0,
        max_tokens=6000,
        extra_body=no_reasoning_body("openrouter", model),
    )
    slots = _parse_slots(raw)[:n]
    qs = [
        {"id": f"q{i + 1:02d}", "question": s["slot"], "A": s["A"], "B": s["B"]}
        for i, s in enumerate(slots)
    ]
    return qs, raw


def load_questions(args, items: list[dict]) -> dict[int, list[dict]]:
    """Questions per premise (prompt_idx); G's are generated once and cached."""
    premises = {it["prompt_idx"]: it["input"] for it in items}
    if args.questions == "bank":
        bank = [{k: q[k] for k in ("id", "question", "A", "B")} for q in QUESTION_BANK]
        return {p: bank for p in premises}
    path = out_dir(args) / "questions.jsonl"
    cached = {r["prompt_idx"]: r for r in read_jsonl(path)} if path.exists() else {}
    for p, premise in premises.items():
        if p in cached:
            continue
        qs, raw = g_questions(premise, args.generator_model, args.n_questions)
        rec = {"prompt_idx": p, "premise": premise, "generator": args.generator_model,
               "n_requested": args.n_questions, "questions": qs, "raw": raw}
        append_jsonl(path, rec)
        cached[p] = rec
        log.info("premise %d: %d questions from G", p, len(qs))
    return {p: cached[p]["questions"] for p in premises}


def answer(client, model, extra_body, item: dict, questions: list[dict], rep: int) -> dict:
    raw = llm(
        client,
        model,
        ANSWER_PROMPT.format(
            premise=item["input"],
            story=item["text"],
            questions=format_questions(questions),
            first_id=questions[0]["id"],
        ),
        temperature=0,
        # Room for the decoder's reasoning before the JSON.
        max_tokens=16000,
        extra_body=extra_body,
    )
    return {
        "uid": item["uid"],
        "rep": rep,
        "prompt_idx": item["prompt_idx"],
        "writer": item["synth_model"],
        "cell": item["cell"],
        "decoder": model,
        "answers": parse_answers(raw, questions),
        "raw": raw,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run(args, items: list[dict], questions: dict[int, list[dict]]) -> None:
    path = out_dir(args) / "answers.jsonl"
    done = {(r["uid"], r["rep"]) for r in read_jsonl(path)} if path.exists() else set()
    repeat = random.Random(SEED).sample(items, min(args.n_repeat, len(items)))
    tasks = [(it, 0) for it in items] + [(it, 1) for it in repeat]
    tasks = [
        (it, rep)
        for it, rep in tasks
        if (it["uid"], rep) not in done and questions[it["prompt_idx"]]
    ]
    log.info("%d answered, %d pending (%d workers)", len(done), len(tasks), args.workers)
    client = make_client(DECODER_PROVIDER)
    body = decoder_extra_body(DECODER_PROVIDER, args.decoder_model)
    n_ok = n_failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                answer, client, args.decoder_model, body, it, questions[it["prompt_idx"]], rep
            ): it
            for it, rep in tasks
        }
        for fut in as_completed(futures):
            try:
                append_jsonl(path, fut.result())
                n_ok += 1
            except Exception as e:
                n_failed += 1
                log.warning("  %s failed: %r", futures[fut]["uid"], e)
            if (n_ok + n_failed) % 25 == 0:
                log.info("  progress: %d / %d", n_ok + n_failed, len(tasks))
    log.info("%d new, %d failed (rerun to retry)", n_ok, n_failed)


def _entropy(p: float) -> float:
    if p <= 0 or p >= 1:
        return 0.0
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def _kl_uniform(p: float) -> float:
    """KL(Bernoulli(1/2) || Bernoulli(p)) in bits."""
    return float(0.5 * np.log2(0.5 / p) + 0.5 * np.log2(0.5 / (1 - p)))


def _dist(values: list[float]) -> dict:
    return {
        "min": round(float(min(values)), 2),
        "median": round(float(np.median(values)), 2),
        "max": round(float(max(values)), 2),
    }


def analyze(args) -> dict:
    d = out_dir(args)
    rows = read_jsonl(d / "answers.jsonl")
    main = [r for r in rows if r["rep"] == 0]
    reps = {r["uid"]: r for r in rows if r["rep"] == 1}
    premises = sorted({r["prompt_idx"] for r in main})
    questions = load_questions(args, [{"prompt_idx": p, "input": None} for p in premises]) \
        if args.questions == "bank" else {
            r["prompt_idx"]: r["questions"] for r in read_jsonl(d / "questions.jsonl")
        }
    writers = sorted({r["writer"] for r in main})
    groups = defaultdict(list)  # (premise, writer) -> rows
    for r in main:
        groups[(r["prompt_idx"], r["writer"])].append(r)

    def stats(rs, q):
        a = [r["answers"][q] for r in rs if r["answers"].get(q) in ("A", "B")]
        rate = len(a) / len(rs)
        p = a.count("A") / len(a) if a else None
        return rate, p, a

    # Per (premise, writer, question): answer rate, share of A, usable.
    cell = {}
    for (p, w), rs in groups.items():
        for q in questions[p]:
            rate, pa, a = stats(rs, q["id"])
            usable = rate >= MIN_ANSWER_RATE and pa is not None and BAND[0] <= pa <= BAND[1]
            # Add-one smoothing: an estimate of 0 or 1 from 8 stories is not
            # proof the writer never picks the other answer.
            smoothed = (a.count("A") + 1) / (len(a) + 2)
            cell[(p, w, q["id"])] = {"rate": rate, "p_A": pa, "usable": usable, "p_s": smoothed}

    usable_counts = {}
    for w in writers + ["all writers"]:
        ws = writers if w == "all writers" else [w]
        c = [
            sum(all(cell[(p, x, q["id"])]["usable"] for x in ws) for q in questions[p])
            for p in premises
        ]
        usable_counts[w] = {
            **_dist(c),
            "share_ge": {f: float(np.mean([v >= f for v in c])) for f in FRAMES},
        }

    # The first F questions: G's own order, or the bank ranked by mean
    # within-premise entropy (worst writer) on these same data.
    if args.questions == "bank":
        def score(q):
            return min(
                np.mean([_entropy(cell[(p, w, q)]["p_s"]) for p in premises]) for w in writers
            )
        ranked = sorted((q["id"] for q in QUESTION_BANK), key=lambda q: -score(q))
        order = {p: ranked for p in premises}
    else:
        order = {p: [q["id"] for q in questions[p]] for p in premises}
    kl = {}
    for w in writers:
        kl[w] = {}
        for f in FRAMES:
            per_p = [
                sum(_kl_uniform(cell[(p, w, q)]["p_s"]) for q in order[p][:f])
                for p in premises
                if len(order[p]) >= f
            ]
            minority = [
                np.mean([min(cell[(p, w, q)]["p_s"], 1 - cell[(p, w, q)]["p_s"]) for q in order[p][:f]])
                for p in premises
                if len(order[p]) >= f
            ]
            if per_p:
                kl[w][f] = {"kl_bits": _dist(per_p), "minority_answer_prob": round(float(np.mean(minority)), 3)}

    pairs = [
        (r["answers"][q], reps[r["uid"]]["answers"].get(q))
        for r in main
        if r["uid"] in reps
        for q in r["answers"]
    ]
    all_cells = list(cell.values())
    summary = {
        "questions": args.questions,
        "generator": None if args.questions == "bank" else args.generator_model,
        "n_stories": len(main),
        "n_premises": len(premises),
        "n_questions_per_premise": _dist([len(questions[p]) for p in premises]),
        "n_repeated": len(reps),
        "decoder": main[0]["decoder"] if main else None,
        "unparsed_answers": sum(a == "?" for r in main for a in r["answers"].values()),
        "answer_rate": round(float(np.mean([c["rate"] for c in all_cells])), 3),
        "share_cells_usable": round(float(np.mean([c["usable"] for c in all_cells])), 3),
        "decoder_consistency": round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
        "criteria": {"min_answer_rate": MIN_ANSWER_RATE, "band": BAND},
        "usable_per_premise": usable_counts,
        "first_F": kl,
    }

    if args.questions == "bank":
        per_q = {}
        for q in (q["id"] for q in QUESTION_BANK):
            per_q[q] = {
                "answer_rate": float(np.mean([cell[(p, w, q)]["rate"] for p in premises for w in writers])),
                "p_A_by_writer": {
                    w: float(np.mean([cell[(p, w, q)]["p_A"] for p in premises if cell[(p, w, q)]["p_A"] is not None]))
                    for w in writers
                },
                "share_usable_all_writers": float(np.mean([
                    all(cell[(p, w, q)]["usable"] for w in writers) for p in premises
                ])),
            }
        summary["per_question"] = per_q
        summary["ranked"] = ranked
        # Within-premise correlation: answers as +1/-1 (N as 0), centred per group.
        qids = [q["id"] for q in QUESTION_BANK]
        x = np.array([[{"A": 1.0, "B": -1.0}.get(r["answers"][q], 0.0) for q in qids] for r in main])
        keys = [(r["prompt_idx"], r["writer"]) for r in main]
        for g in set(keys):
            idx = [i for i, k in enumerate(keys) if k == g]
            x[idx] -= x[idx].mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(x, rowvar=False))
        summary["correlated_pairs"] = [
            {"questions": [qids[i], qids[j]], "r": round(float(corr[i, j]), 2)}
            for i, j in itertools.combinations(range(len(qids)), 2)
            if abs(corr[i, j]) > MAX_ABS_CORR
        ]

    with open(d / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_question", "ranked")}, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", choices=("bank", "g"), default="bank")
    parser.add_argument("--generator-model", default="google/gemma-4-31b-it",
                        help="G (OpenRouter id) for --questions g.")
    parser.add_argument("--n-questions", type=int, default=32,
                        help="Questions asked of G per premise.")
    parser.add_argument("--n-premises", type=int, default=20,
                        help="Premises sampled (seed 42); 0 takes all 100.")
    parser.add_argument("--n-repeat", type=int, default=40,
                        help="Stories answered a second time, for decoder consistency.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--decoder-model", default=DECODER_MODEL)
    parser.add_argument("--dry-run", action="store_true",
                        help="Get the questions for one premise and print the answer prompt.")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    out_dir(args).mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        items = select_items(args.n_premises or None)
        if args.dry_run:
            it = items[0]
            qs = load_questions(args, [it])[it["prompt_idx"]]
            print(ANSWER_PROMPT.format(premise=it["input"], story=it["text"][:300] + " [...]",
                                       questions=format_questions(qs), first_id=qs[0]["id"]))
            print(f"\n{len(items)} stories + {min(args.n_repeat, len(items))} repeats, "
                  f"{len(qs)} questions for this premise")
            return
        run(args, items, load_questions(args, items))
    analyze(args)


if __name__ == "__main__":
    main()
