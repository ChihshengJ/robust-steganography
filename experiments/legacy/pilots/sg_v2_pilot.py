"""Pilot analysis: StorySlot with goal-oriented prompts (10-04).

The stego writer is told it is writing a steganographic text whose only goal is
to read as an ordinary story from the premise, every element recognizable but
not necessarily word for word (STORY_SYNTHESIS_PROMPT); the normal writer gets
the premise and a length only (STORY_NORMAL_PROMPT). Texts are generated into a
pilot data dir on the detection set's first premises:

    D=data/experiments/pilots/sg_v2
    python -m experiments.phase1_generation.phase1_generate --system story \
        --capacity 8 --track detection --data-dir $D --limit 30 \
        --story-prompts story_prompts_detection.json \
        --synth-provider openai --synth-model gpt-6-sol \
        --generator-provider openrouter --generator-model google/gemma-4-31b-it
    python -m experiments.phase1_generation.phase1_normal --system story \
        --data-dir $D --dirs 'detection/story_cap*'
    python -m experiments.pilots.sg_v2_pilot

Reports, per configuration and F, for the new texts and for the detection
set's texts in the same configuration on the same premises (old prompts):
- clean recovery (new texts only), decoded with the encoder's G output, so G's
  determinism is not under test;
- a word-level detector (TF-IDF word 1-2 grams + logistic regression, leave one
  premise out): paired accuracy of stegotext vs its normal;
- style, stego vs normal: share of words inside dialogue, mean sentence
  length, paragraphs; and the share of the chosen details that appear word
  for word in the stegotext.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.pilots.sg_edit_pilot import paired_word_detector
from experiments.utils.io import read_jsonl
from experiments.utils.stegoanalysis_common import detection_cells
from experiments.utils.system_factory import (
    DECODER_MODEL,
    DECODER_PROVIDER,
    decoder_extra_body,
    make_client,
    make_story,
    restore_system_state,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

PILOT_DEFAULT = Path("data/experiments/pilots/sg_v2")
QUOTE = re.compile(r"[\"“]([^\"”]+)[\"”]")
SENT = re.compile(r"(?<=[.!?])[\"”]?\s+")
ARTICLE = re.compile(r"^(a|an|the)\s+", re.I)


def cells(root: Path) -> dict[str, list[dict]]:
    """Cell name -> stego records, each with its normal text as ``normal``."""
    out = {}
    for d in detection_cells(root, "story", None):
        normals = {r["paired_stego_id"]: r for r in read_jsonl(d / "story_normal.jsonl")}
        recs = []
        for s in read_jsonl(d / "story_stego.jsonl"):
            if s["id"] in normals:
                s["normal"] = normals[s["id"]]["text"]
                recs.append(s)
        out[d.name] = recs
    return out


def style(text: str) -> dict[str, float]:
    words = len(text.split())
    dialogue = sum(len(m.split()) for m in QUOTE.findall(text))
    sents = [s for s in SENT.split(text) if s.strip()]
    paras = [p for p in text.split("\n") if p.strip()]
    return {
        "dialogue_share": dialogue / max(words, 1),
        "sentence_words": words / max(len(sents), 1),
        "paragraphs": len(paras),
        "words": words,
    }


def verbatim(rec: dict) -> float:
    text = rec["text"].lower()
    chosen = [ARTICLE.sub("", a["chosen"].lower().strip()) for a in rec["metadata"]["assigned"]]
    return float(np.mean([c in text for c in chosen])) if chosen else float("nan")


def decode_all(recs: list[dict], workers: int) -> dict[str, float]:
    def one(rec):
        system = make_story(
            make_client(DECODER_PROVIDER),
            make_client("openrouter"),
            len(rec["metadata"]["slots"]),
            decoder_model=DECODER_MODEL,
            decoder_extra_body=decoder_extra_body(DECODER_PROVIDER, DECODER_MODEL),
        )
        restore_system_state(system, rec["system_state"])
        got = [int(b) for b in system.recover_message(rec["text"], slots=rec["metadata"]["slots"])]
        want = rec["message_bits"]
        return rec["_uid"], float(np.mean([a == b for a, b in zip(want, got)]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, recs))


def mean(xs) -> float:
    return round(float(np.nanmean(xs)), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pilot", type=Path, default=PILOT_DEFAULT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-decode", action="store_true")
    args = parser.parse_args()

    new = cells(args.pilot)
    old_all = cells(Path("data/experiments"))
    summary = {"cells": {}}
    acc = {}
    if not args.no_decode:
        recs = [r | {"_uid": f"{c}/{r['id']}"} for c, rs in new.items() for r in rs]
        log.info("decoding %d stegotexts", len(recs))
        acc = decode_all(recs, args.workers)
    for cell, recs in sorted(new.items()):
        premises = {r["prompt_idx"] for r in recs}
        old = [r for r in old_all.get(cell, []) if r["prompt_idx"] in premises]
        for name, rs in (("new", recs), ("old", old)):
            if not rs:
                continue
            st = {side: [style(r[k]) for r in rs] for side, k in (("stego", "text"), ("normal", "normal"))}
            c = {
                "n_pairs": len(rs),
                "word_detector": paired_word_detector([(r["prompt_idx"], r["text"], r["normal"]) for r in rs]),
                "style": {
                    side: {f: mean([s[f] for s in v]) for f in v[0]} for side, v in st.items()
                },
                "verbatim_details": mean([verbatim(r) for r in rs]),
            }
            if name == "new" and acc:
                a = [acc[f"{cell}/{r['id']}"] for r in rs]
                c["bit_accuracy"] = mean(a)
                c["message_recovered"] = mean([x == 1.0 for x in a])
            summary["cells"][f"{name} {cell}"] = c
    with open(args.pilot / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    for k, c in summary["cells"].items():
        s, n = c["style"]["stego"], c["style"]["normal"]
        print(f"{k:62s} det {c['word_detector']['paired_accuracy']:.2f} {c['word_detector']['ci95']} "
              f"bits {c.get('bit_accuracy', '-')} msg {c.get('message_recovered', '-')} | "
              f"dialogue {s['dialogue_share']:.2f}/{n['dialogue_share']:.2f} "
              f"sent {s['sentence_words']:.1f}/{n['sentence_words']:.1f} "
              f"paras {s['paragraphs']:.0f}/{n['paragraphs']:.0f} words {s['words']:.0f}/{n['words']:.0f} "
              f"verbatim {c['verbatim_details']:.2f}")


if __name__ == "__main__":
    main()
