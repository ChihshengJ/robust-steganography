"""Resample stegotexts whose writer output degenerated (ARR October revision).

A few writer outputs end in thousands of tokens of loops (run-together words,
counting, word lists), and a few stop mid-sentence (the provider ends the
response early; ``llm`` retries only empty ones). A stegotext is degenerate
when it

    * is more than LENGTH_FACTOR x its cell's median length in words,
    * contains a run of more than MAX_RUN characters without whitespace, or
    * does not end a sentence: its last character, past closing quotes,
      brackets and markdown emphasis, is not one of SENTENCE_END.

The rule is applied to every stegotext of every cell (both tracks), so no text
is picked by hand. A degenerate stegotext is regenerated with only the writer
resampled: the same message bits and the same G output (SG: the slots stored in
the record replace the G call; LR: the keyed reference selection is
deterministic), checked to give the same assignment. Up to MAX_ATTEMPTS
samples; one that is degenerate again is not kept.

Per regenerated stegotext, in its cell:

    {system}_stego.jsonl        the record replaced in place (same id), with a
                                ``regenerated`` field (rule, attempts, old
                                length); the file first copied to
                                {system}_stego.jsonl.bak-degenerate
    {system}_degenerate.jsonl   the old record, and its normal generation
    {system}_normal.jsonl       its normal generation removed, so the payload
                                grid's ``normal`` stage writes a new one
                                length-matched to the new stegotext

Judge outputs under phase2_metrics/detection/ that judged the old texts (same
uid) are removed too, so the resumable judges redo them.

Usage:
    python -m experiments.phase1_generation.regenerate_degenerate --dry-run
    python -m experiments.phase1_generation.regenerate_degenerate
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.phase1_generation.phase1_generate import (
    config_system_kwargs,
    make_text_record,
)
from experiments.utils.io import TRACKS, append_jsonl, read_jsonl
from experiments.utils.system_factory import (
    make_litreview,
    make_story,
    provider_for_base_url,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

LENGTH_FACTOR = 3.0
MAX_RUN = 100
MAX_ATTEMPTS = 3
SENTENCE_END = ".!?…"
CLOSERS = "\"'”’)]}*_`"


def degenerate_reason(text: str, cell_median: float) -> str | None:
    words = len(text.split())
    if words > LENGTH_FACTOR * cell_median:
        return f"{words} words > {LENGTH_FACTOR:g} x cell median {cell_median:.0f}"
    run = max((len(m) for m in re.findall(r"\S+", text)), default=0)
    if run > MAX_RUN:
        return f"{run}-character run without whitespace"
    end = text.rstrip().rstrip(CLOSERS + " \t\n")
    if not end or end[-1] not in SENTENCE_END:
        return f"ends mid-sentence: {text.rstrip()[-30:]!r}"
    return None


def stego_cells(root: Path) -> list[tuple[Path, str]]:
    return [
        (path.parent, system)
        for track in TRACKS
        for system in ("story", "litreview")
        for path in sorted((root / track).glob(f"*/{system}_stego.jsonl"))
    ]


def build_system(system: str, record: dict):
    """The system that wrote ``record``, from its stored configuration."""
    stored = record["metadata"]["config"]
    config = {
        "synth_provider": provider_for_base_url(stored.get("synth_base_url")),
        "synth_model": stored["synth_model"],
        "synth_temperature": stored["synth_temperature"],
        "synth_top_p": stored["synth_top_p"],
        "generator_model": stored.get("generator_model"),
    }
    kwargs = config_system_kwargs(system, config, stored.get("generator_extra_body"))
    client = kwargs["synth_client"]
    if system == "litreview":
        key = record["system_state"].get("key", "default")
        built = make_litreview(client, key=key, **kwargs)
    else:
        built = make_story(
            client,
            None,  # G is not called: its stored output is replayed
            n_slots=stored["n_slots"],
            slot_margin=stored["slot_margin"],
            **kwargs,
        )
        slots = record["metadata"]["slots"]
        built.generate_slots = lambda premise: slots
    # The writer's reasoning setting must be the one the record was written
    # with, not today's default.
    built.synth_extra_body = stored["synth_extra_body"]
    # Keys a record predates (fields added to the config later) are not compared.
    current = built.generation_config()
    if any(current.get(k) != v for k, v in stored.items() if k != "generator_base_url"):
        raise SystemExit(f"{record['id']}: rebuilt configuration differs from the stored one")
    return built


def regenerate(system: str, record: dict, cell_median: float) -> tuple[dict, int]:
    """A new, non-degenerate record with the same message and G output."""
    built = build_system(system, record)
    seed = record["prompt"] if system == "story" else record["system_state"]["corpus_idx"]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = built.hide_message(record["message_bits"], seed)
        meta = built._last_metadata
        same = (
            meta["assigned"] == record["metadata"]["assigned"]
            if system == "story"
            else meta["selected_refs"] == record["metadata"]["selected_refs"]
        )
        if not same:
            raise SystemExit(f"{record['id']}: re-encoding changed the assignment")
        reason = degenerate_reason(text, cell_median)
        if reason is None:
            state = (
                {"premise": built._premise, "error_encoded_length": built._error_encoded_length}
                if system == "story"
                else {
                    "error_encoded_length": built._error_encoded_length,
                    "corpus_idx": record["system_state"]["corpus_idx"],
                    **({"key": built.key} if "key" in record["system_state"] else {}),
                }
            )
            new = make_text_record(
                record_id=record["id"],
                system=system,
                text_type="stego",
                prompt_idx=record["prompt_idx"],
                prompt=record["prompt"],
                text=text,
                message_bits=record["message_bits"],
                system_state=state,
                metadata=meta,
            )
            return new, attempt
        log.warning("  attempt %d degenerate again: %s", attempt, reason)
    raise SystemExit(f"{record['id']}: degenerate in all {MAX_ATTEMPTS} attempts")


def rewrite_jsonl(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def drop_judgments(data_dir: Path, uids: set[str]) -> None:
    """Remove judge records of the old texts (LLM-judge detector: ``uid``;
    quality judges: ``stego_uid``/``normal_uid``)."""
    root = data_dir / "phase2_metrics" / "detection"
    for path in sorted(root.rglob("*.jsonl")) if root.exists() else []:
        if path.name.endswith("_predictions.jsonl"):
            continue  # rewritten from the raw judgments on the next run
        records = read_jsonl(path)
        keep = [
            r for r in records
            if not {r.get("uid"), r.get("stego_uid"), r.get("normal_uid")} & uids
        ]  # fmt: skip
        if len(keep) < len(records):
            rewrite_jsonl(path, keep)
            log.info("  removed %d judgments from %s", len(records) - len(keep), path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/experiments"))
    ap.add_argument("--dry-run", action="store_true", help="List degenerate texts only.")
    args = ap.parse_args()

    root = args.data_dir / "phase1_texts"
    stale_uids: set[str] = set()
    n_found = 0
    for cell, system in stego_cells(root):
        stego_path = cell / f"{system}_stego.jsonl"
        records = read_jsonl(stego_path)
        median = float(np.median([len(r["text"].split()) for r in records]))
        flagged = [
            (k, reason)
            for k, r in enumerate(records)
            if (reason := degenerate_reason(r["text"], median)) is not None
        ]
        normal_path = cell / f"{system}_normal.jsonl"
        normals = read_jsonl(normal_path) if normal_path.exists() else []
        flagged_ids = {records[k]["id"] for k, _ in flagged}
        for r in normals:
            # A flagged stegotext's normal is length-matched to it, and replaced.
            if r.get("paired_stego_id") in flagged_ids:
                continue
            if (reason := degenerate_reason(r["text"], median)) is not None:
                log.warning("%s/%s normal %s: %s (not regenerated; check)",
                            cell.parent.name, cell.name, r["id"], reason)  # fmt: skip
        if not flagged:
            continue
        n_found += len(flagged)
        for k, reason in flagged:
            log.info("%s/%s %s: %s", cell.parent.name, cell.name, records[k]["id"], reason)
        if args.dry_run:
            continue

        shutil.copy(stego_path, stego_path.with_suffix(".jsonl.bak-degenerate"))
        log_path = cell / f"{system}_degenerate.jsonl"
        for k, reason in flagged:
            old = records[k]
            new, attempts = regenerate(system, old, median)
            new["regenerated"] = {
                "rule": reason,
                "attempts": attempts,
                "old_word_count": old["word_count"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            records[k] = new
            rewrite_jsonl(stego_path, records)  # after each, so a crash keeps the done ones
            append_jsonl(log_path, {"kind": "stego", "rule": reason, **old})
            log.info("  regenerated %s: %d -> %d words (%d attempt(s))",
                     old["id"], old["word_count"], new["word_count"], attempts)  # fmt: skip

            paired = [n for n in normals if n.get("paired_stego_id") == old["id"]]
            for n in paired:
                append_jsonl(log_path, {"kind": "normal", **n})
            if paired:
                normals = [n for n in normals if n.get("paired_stego_id") != old["id"]]
                rewrite_jsonl(normal_path, normals)
                log.info("  removed its normal generation; rerun the normal stage")
            stale_uids |= {f"{cell.name}/{old['id']}"} | {f"{cell.name}/{n['id']}" for n in paired}

    log.info("%d degenerate stegotext(s)%s", n_found, " (dry run)" if args.dry_run else "")
    if stale_uids:
        drop_judgments(args.data_dir, stale_uids)


if __name__ == "__main__":
    main()
