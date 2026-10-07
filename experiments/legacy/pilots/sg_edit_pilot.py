"""Pilot: StorySlot v2 encoding (normal story + edits) — recovery and detectability.

Per premise and writer W, the encoder (StoryQuestionSystem) has W write a
normal story, asks the decoder G's questions about it, and has W revise it
until every answer carries the message (at most --max-edit-rounds revisions).
Each (premise, writer) also gets one independent normal story from the same
prompt, the comparison text.

Reports, per writer and F:
- clean recovery: bit accuracy and whole-message recovery, from a fresh decode
  of the final story (with the encoder's G output, so G's determinism is not
  under test);
- the edit load: answers wrong before any edit (about F/2 expected), revisions
  used, answers still wrong after the last one, how much of the base story the
  revisions changed (word-level), and the length change;
- a word-level detector (TF-IDF word 1-2 grams + logistic regression, leave one
  premise out): paired accuracy of stegotext vs the independent normal story,
  next to two references on the same premises: the base story vs the normal
  story (two normal samples: the floor), and the current pipeline's
  stegotext vs its normal from the detection set (same writer, G and F).

Premises: 20 of the detection set's 100, disjoint from the question-balance
pilot's sample.

Usage:
    python -m experiments.pilots.sg_edit_pilot --generator-model google/gemma-4-31b-it
    python -m experiments.pilots.sg_edit_pilot --analyze-only
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.utils.configs import default_config
from experiments.utils.io import append_jsonl, read_jsonl
from experiments.utils.stegoanalysis_common import load_detection_set
from experiments.utils.system_factory import (
    DECODER_MODEL,
    DECODER_PROVIDER,
    decoder_extra_body,
    default_sampling_only,
    make_client,
    make_story_questions,
    no_reasoning_body,
    writer_extra_body,
)
from experiments.utils.token_counter import count_words
from systems.config.story_prompts import STORY_NORMAL_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

PILOT_DIR = Path("data/experiments/pilots/sg_edit")
WRITERS = ("openai:gpt-6-sol", "openrouter:deepseek/deepseek-v4.1-flash")
SEED = 42
# The question-balance pilot's premise sample (its seed and size).
BALANCE_SEED, BALANCE_N = 42, 20


def out_dir(args) -> Path:
    return PILOT_DIR / args.generator_model.split("/")[-1]


def premises(n: int) -> dict[int, str]:
    """``n`` premises (prompt_idx -> premise) outside the balance pilot's."""
    items = [it for it in load_detection_set(Path("data/experiments"), "story") if it["label"] == 0]
    all_p = {it["prompt_idx"]: it["input"] for it in items}
    taken = set(random.Random(BALANCE_SEED).sample(sorted(all_p), BALANCE_N))
    rest = sorted(set(all_p) - taken)
    return {p: all_p[p] for p in sorted(random.Random(SEED + 1).sample(rest, n))}


def build(args, writer: str, frame: int):
    provider, model = writer.split(":", 1)
    sampling = default_config("story")
    no_sampling = default_sampling_only(provider, model)
    return make_story_questions(
        make_client(DECODER_PROVIDER),
        make_client("openrouter"),
        frame,
        target_words=args.target_words,
        max_edit_rounds=args.max_edit_rounds,
        generator_model=args.generator_model,
        generator_extra_body=no_reasoning_body("openrouter", args.generator_model),
        synth_client=make_client(provider),
        synth_model=model,
        synth_temperature=None if no_sampling else sampling["synth_temperature"],
        synth_top_p=None if no_sampling else sampling["synth_top_p"],
        synth_extra_body=writer_extra_body(provider, model),
        decoder_model=args.decoder_model,
        decoder_extra_body=decoder_extra_body(DECODER_PROVIDER, args.decoder_model),
    )


def normal_job(args, p: int, premise: str, writer: str) -> dict:
    system = build(args, writer, 8)
    text = system._write(
        STORY_NORMAL_PROMPT.format(target_words=args.target_words, premise=premise)
    )
    return {"kind": "normal", "prompt_idx": p, "writer": writer, "text": text,
            "words": count_words(text), "timestamp": datetime.now(timezone.utc).isoformat()}


def stego_job(args, p: int, premise: str, writer: str, frame: int) -> dict:
    rng = random.Random(f"{SEED}-{p}-{writer}-{frame}")
    bits = [rng.randint(0, 1) for _ in range(frame)]
    system = build(args, writer, frame)
    text = system.hide_message(bits, premise)
    meta = system._last_metadata
    recovered = [int(b) for b in system.recover_message(text, slots=meta["slots"])]
    edit = meta["edit"]
    base_w, final_w = edit["base_story"].split(), text.split()
    return {
        "kind": "stego", "prompt_idx": p, "writer": writer, "F": frame,
        "message_bits": bits, "recovered_bits": recovered,
        "bit_accuracy": float(np.mean([a == b for a, b in zip(bits, recovered)])),
        "text": text, "words": count_words(text),
        "base_words": count_words(edit["base_story"]),
        "changed_fraction": 1 - difflib.SequenceMatcher(None, base_w, final_w, autojunk=False).ratio(),
        "slots": meta["slots"], "assigned": meta["assigned"], "edit": edit,
        "config": meta["config"], "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run(args) -> None:
    d = out_dir(args)
    path = d / "records.jsonl"
    done = {
        (r["kind"], r["prompt_idx"], r["writer"], r.get("F")) for r in read_jsonl(path)
    } if path.exists() else set()
    ps = premises(args.n_premises)
    jobs = []
    for p, premise in ps.items():
        for w in args.writers:
            if ("normal", p, w, None) not in done:
                jobs.append((normal_job, (args, p, premise, w)))
            for f in args.frames:
                if ("stego", p, w, f) not in done:
                    jobs.append((stego_job, (args, p, premise, w, f)))
    log.info("%d done, %d pending (%d workers)", len(done), len(jobs), args.workers)
    n_ok = n_failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fn, *a): a[1:] for fn, a in jobs}
        for fut in as_completed(futures):
            try:
                append_jsonl(path, fut.result())
                n_ok += 1
            except Exception as e:
                n_failed += 1
                log.warning("  %s failed: %r", futures[fut], e)
            if (n_ok + n_failed) % 10 == 0:
                log.info("  progress: %d / %d", n_ok + n_failed, len(jobs))
    log.info("%d new, %d failed (rerun to retry)", n_ok, n_failed)


def paired_word_detector(pairs: list[tuple[int, str, str]]) -> dict:
    """Leave-one-premise-out TF-IDF + LR; pairs are (premise, positive, negative).
    Paired accuracy: the positive text scores above its negative."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    groups = sorted({g for g, _, _ in pairs})
    wins = []
    for g in groups:
        train = [(a, b) for h, a, b in pairs if h != g]
        test = [(a, b) for h, a, b in pairs if h == g]
        texts = [t for a, b in train for t in (a, b)]
        labels = [y for _ in train for y in (1, 0)]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000, C=10)
        clf.fit(vec.fit_transform(texts), labels)
        for a, b in test:
            pa, pb = clf.predict_proba(vec.transform([a, b]))[:, 1]
            wins.append(1.0 if pa > pb else 0.5 if pa == pb else 0.0)
    wins = np.array(wins)
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(wins, len(wins)).mean() for _ in range(2000)]
    return {"n_pairs": len(wins), "paired_accuracy": round(float(wins.mean()), 3),
            "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]}


def analyze(args) -> dict:
    d = out_dir(args)
    rows = read_jsonl(d / "records.jsonl")
    normals = {(r["prompt_idx"], r["writer"]): r for r in rows if r["kind"] == "normal"}
    stegos = [r for r in rows if r["kind"] == "stego"]
    g_slug = args.generator_model.split("/")[-1]
    old = defaultdict(dict)  # (writer model, F) -> prompt_idx -> (stego, normal)
    for it in load_detection_set(Path("data/experiments"), "story"):
        if it["generator_model"] and it["generator_model"].split("/")[-1] != g_slug:
            continue
        old[(it["synth_model"], it["F"])].setdefault(it["prompt_idx"], {})[it["label"]] = it["text"]

    summary = {"generator": args.generator_model, "decoder": args.decoder_model,
               "target_words": args.target_words, "max_edit_rounds": args.max_edit_rounds,
               "cells": {}}
    by = defaultdict(list)
    for r in stegos:
        by[(r["writer"], r["F"])].append(r)
    for (w, f), rs in sorted(by.items()):
        model = w.split(":", 1)[1]
        first = [len(r["edit"]["rounds"][0]["mismatched"]) for r in rs]
        cell = {
            "n": len(rs),
            "bit_accuracy": round(float(np.mean([r["bit_accuracy"] for r in rs])), 3),
            "message_recovered": round(float(np.mean([r["bit_accuracy"] == 1.0 for r in rs])), 3),
            "wrong_before_edit": round(float(np.mean(first)), 2),
            "edits_used": round(float(np.mean([r["edit"]["n_edits"] for r in rs])), 2),
            "wrong_after_edits": round(float(np.mean([r["edit"]["mismatched_after"] for r in rs])), 2),
            "changed_fraction": round(float(np.mean([r["changed_fraction"] for r in rs])), 3),
            "length_ratio_vs_base": round(float(np.mean([r["words"] / r["base_words"] for r in rs])), 3),
        }
        pairs = [(r["prompt_idx"], r["text"], normals[(r["prompt_idx"], w)]["text"])
                 for r in rs if (r["prompt_idx"], w) in normals]
        floor = [(r["prompt_idx"], r["edit"]["base_story"], normals[(r["prompt_idx"], w)]["text"])
                 for r in rs if (r["prompt_idx"], w) in normals]
        cur = [(p, t[1], t[0]) for p, t in old[(model, f)].items()
               if p in {r["prompt_idx"] for r in rs} and len(t) == 2]
        cell["word_detector"] = {
            "v2_stego_vs_normal": paired_word_detector(pairs) if len(pairs) > 2 else None,
            "base_vs_normal": paired_word_detector(floor) if len(floor) > 2 else None,
            "current_pipeline": paired_word_detector(cur) if len(cur) > 2 else None,
        }
        summary["cells"][f"{model} F={f}"] = cell
    with open(d / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--generator-model", default="google/gemma-4-31b-it")
    parser.add_argument("--writers", default=",".join(WRITERS),
                        type=lambda s: s.split(","))
    parser.add_argument("--frames", default="8,16,32", type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-premises", type=int, default=20)
    parser.add_argument("--target-words", type=int, default=900)
    parser.add_argument("--max-edit-rounds", type=int, default=2)
    parser.add_argument("--decoder-model", default=DECODER_MODEL)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    out_dir(args).mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        run(args)
    analyze(args)


if __name__ == "__main__":
    main()
