"""Phase 4a: Decode attacked stego texts and compute BER.

Reads ``data/experiments/phase3_attacks/{system}_attacked.jsonl``, restores
each stego's system state, calls ``system.recover_message(attacked_text)``,
and writes one JSONL record per (source_id, attack_label, tampering, run_idx)
to ``data/experiments/phase4_decode/{system}_decoded.jsonl``.

Optionally also decodes the *original* (unattacked) stego texts as a
``no_attack`` baseline so Phase 4c can report "BER (no attack)" without a
separate run. Enabled by default; turn off with ``--no-baseline``.

The original ``message_bits`` are looked up from
``data/experiments/phase1_texts/{system}_stego.jsonl`` by ``source_id``.

StorySlot's receiver regenerates G(premise) once per stego, not once per
decode, and keeps it in ``{system}_g_cache.jsonl`` next to the decoded file,
each entry marked with whether it matches the sender's encode-time output.
Decoded records carry that as ``g_matches_encode`` (None for other systems).
``--g-cache-only`` builds that cache alone, from the Phase 1 records, before
any attack exists (see run_g_cache); ``--g-cache-verify`` regenerates it in
another server session and logs agreement to ``{system}_g_verify.jsonl``.

The semantic systems decode with an LLM (``--decoder-model`` on
``--decoder-provider``, default GPT-6-sol on OpenAI, reasoning off, temperature
0; DeepSeek V4.1 Flash on OpenRouter before 10-05); each record names it. A decoded file holds one decoder only: resuming it
with another is refused.

Output schema:

    {
      "id": "story_s_000_global_paraphrase_1.0_run0",
      "source_id": "story_s_000",
      "system": "story",
      "attack_label": "global_paraphrase",
      "attack_type": "paraphrase",
      "attacker_model": "gpt-4.1",
      "local": false,
      "tampering_level": 1.0,
      "run_idx": 0,
      "original_bits": [...],
      "recovered_bits": [...],
      "bitwise_accuracy": 0.833,
      "bit_error_rate": 0.167,
      "perfect_recovery": false,
      "num_bit_errors": 1,
      "error": null,
      "g_matches_encode": null,
      "decoder_model": "gpt-6-sol",
      "decoder_provider": "openai"
    }

Resumable: ids already present in the output JSONL are skipped on resume.
Usage:
    python -m experiments.phase4_decode.phase4a_decode --system all
    python -m experiments.phase4_decode.phase4a_decode --system litreview
    python -m experiments.phase4_decode.phase4a_decode \
        --system story --attack global_paraphrase --limit 10  # smoke test
    python -m experiments.phase4_decode.phase4a_decode --system all --dry-run
    python -m experiments.phase4_decode.phase4a_decode --system litreview --no-baseline
    python -m experiments.phase4_decode.phase4a_decode --system story \
        --decoder-provider openai --decoder-model gpt-4.1
    python -m experiments.phase4_decode.phase4a_decode --system story \
        --subdir recovery/story_cap32_... --g-cache-only
"""

from __future__ import annotations

import argparse
import inspect
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import openai
from tqdm import tqdm

from experiments.utils.attackers import attacker_of
from experiments.utils.io import (
    TRACKS,
    append_jsonl,
    inputs_path,
    load_completed_ids,
    load_records_map,
    read_jsonl,
    read_stego_records,
    resolve_subdir,
)
from experiments.utils.metrics import bit_error_rate
from experiments.utils.system_factory import (
    DECODER_MODEL,
    DECODER_PROVIDER,
    PROVIDERS,
    decoder_extra_body,
    make_client,
    make_clients,
    make_discop,
    make_litreview,
    make_story,
    restore_system_state,
)
from systems import StegSystem

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
)
log = logging.getLogger(__name__)

SYSTEMS = ("story", "litreview")
# In-house token-level baselines: selectable explicitly but excluded from "all".
BASELINE_LM_SYSTEMS = ("discop",)
# Decoded records without a decoder_model predate --decoder-model; all of them
# were decoded with GPT-4.1.
LEGACY_DECODER = "gpt-4.1"


# ---------------------------------------------------------------------------
# System construction
# ---------------------------------------------------------------------------


def build_system(
    system: str,
    client,
    generator_client,
    n_slots: int = 20,
    slot_margin: int = 0,
    baseline_model: str | None = None,
    decoder: tuple[str, str] = (DECODER_PROVIDER, DECODER_MODEL),
):
    """Build the decode-side system.

    ``decoder`` is the (provider, model) that decodes the semantic systems.

    ``n_slots``/``slot_margin`` must be the StorySlot shape the records were
    encoded with (run_system takes them from the Phase 1 config): they change
    G's prompt, so any other shape regenerates different slots.

    ``baseline_model`` names the local LM for Discop. It must be the one
    that *encoded* the records, not whatever ``$BASELINE_MODEL`` currently says:
    a different model gives different per-step distributions, so every recovered
    bit would be chance. Callers pass the model recorded in Phase 1 metadata;
    None falls back to the factory default.
    """
    if system == "discop":
        return make_discop(model_name=baseline_model)
    provider, model = decoder
    decoder_kwargs = {
        "decoder_client": make_client(provider),
        "decoder_model": model,
        "decoder_extra_body": decoder_extra_body(provider, model),
    }
    if system == "story":
        return make_story(
            client,
            generator_client,
            n_slots=n_slots,
            slot_margin=slot_margin,
            **decoder_kwargs,
        )
    if system == "litreview":
        return make_litreview(client, **decoder_kwargs)
    raise ValueError(f"Unknown system: {system}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def baseline_id(source_id: str) -> str:
    return f"{source_id}_no_attack_0_run0"


def token_channel_id(source_id: str) -> str:
    return f"{source_id}_no_attack_tokenchannel_run0"


def make_token_channel_record(stego_rec: dict) -> dict | None:
    """Clean-channel decode of the ids the encoder emitted, not of the text.

    Only the token-level baselines have this: their Phase 1 metadata carries
    ``token_ids``. It is the scheme's own ceiling — no transport in between, so
    a correct implementation recovers the payload exactly. The ordinary
    ``no_attack`` row decodes the *text*, which for these schemes is already a
    lossy channel (greedy BPE re-merges tokens the sampler emitted separately),
    so the two rows differ and the gap is a real property worth reporting rather
    than a bug to hide.
    """
    token_ids = (stego_rec.get("metadata") or {}).get("token_ids")
    if not token_ids:
        return None
    rec = make_baseline_record(stego_rec)
    rec["id"] = token_channel_id(stego_rec["id"])
    rec["attack_label"] = "no_attack_token_channel"
    rec["attack_type"] = "no_attack_token_channel"
    rec["token_ids"] = list(token_ids)
    return rec


def make_baseline_record(stego_rec: dict) -> dict:
    """Build a synthetic 'attack' record that points at the original stego text."""
    return {
        "id": baseline_id(stego_rec["id"]),
        "source_id": stego_rec["id"],
        "source_text_type": "stego",
        "system": stego_rec["system"],
        "attack_label": "no_attack",
        "attack_type": "no_attack",
        "local": False,
        "tampering_level": 0.0,
        "run_idx": 0,
        "original_text": stego_rec["text"],
        "attacked_text": stego_rec["text"],
        "system_state": stego_rec.get("system_state"),
    }


# Systems whose receiver regenerates a G(x) output from the public input before
# decoding: StorySlot's A/B slots. See build_g_cache.
G_SYSTEMS = frozenset({"story"})


def build_g_cache(
    system: str,
    system_obj: StegSystem,
    stego_by_id: dict[str, dict],
    source_ids: set[str],
    cache_path: Path,
) -> dict[str, dict]:
    """The receiver's G(premise) per source, computed once and persisted.

    The receiver regenerates G(x) from the public input; under the pinned engine
    it is deterministic, so one call per input serves every attacked text of it
    instead of one call per decode. Each entry records whether the receiver's
    output equals the sender's encode-time one (``matches_encode``; None when
    the stego record predates storing it). On a mismatch sender and receiver
    disagree on the slots, and that source can fail with no attack at all.

    Entries already in ``cache_path`` are reused, so a resumed run keeps
    decoding with the receiver output it started with. Each entry records the
    slot shape it was generated with, and a cache built under another shape is
    refused rather than reused.
    """
    shape = {"n_slots": system_obj.n_slots, "slot_margin": system_obj.slot_margin}
    cache = {r["source_id"]: r for r in read_jsonl(cache_path)}
    stale = sorted(
        sid
        for sid, e in cache.items()
        if any(k in e and e[k] != v for k, v in shape.items())
    )
    if stale:
        raise SystemExit(
            f"[{system}] {cache_path} holds G outputs for another slot shape "
            f"than {shape} ({len(stale)} sources, e.g. {stale[0]}). Move it "
            "aside or decode into a different --subdir."
        )
    n_reused = len(source_ids & cache.keys())
    for sid in sorted(source_ids - cache.keys()):
        stego_rec = stego_by_id[sid]
        premise = (stego_rec.get("system_state") or {}).get("premise")
        if premise is None:
            log.warning(
                "[%s] %s has no premise; its decodes regenerate G per text",
                system,
                sid,
            )
            continue
        slots = system_obj.generate_slots(premise)
        encode_slots = (stego_rec.get("metadata") or {}).get("slots")
        entry = {
            "source_id": sid,
            "premise": premise,
            **shape,
            "slots": slots,
            "matches_encode": None if encode_slots is None else slots == encode_slots,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(cache_path, entry)
        cache[sid] = entry

    entries = [cache[s] for s in source_ids if s in cache]
    checked = [e for e in entries if e["matches_encode"] is not None]
    mismatched = sorted(e["source_id"] for e in checked if not e["matches_encode"])
    log.info(
        "[%s] G cache %s: %d computed, %d reused; receiver G matches encode-time G "
        "on %d/%d checked sources",
        system,
        cache_path,
        len(entries) - n_reused,
        n_reused,
        len(checked) - len(mismatched),
        len(checked),
    )
    if mismatched:
        log.warning(
            "[%s] receiver G differs from encode-time G for %d sources: %s",
            system,
            len(mismatched),
            ", ".join(mismatched),
        )
    return cache


def story_slot_shape(
    stego_by_id: dict[str, dict], n_slots: int, slot_margin: int
) -> tuple[int, int]:
    """The (n_slots, slot_margin) the Phase 1 records were encoded with.

    The slot shape changes G's prompt, so it has to be the encoder's. Records
    that predate storing it fall back to the given values."""
    shapes = {
        (cfg["n_slots"], cfg.get("slot_margin", 0))
        for r in stego_by_id.values()
        if "n_slots" in (cfg := (r.get("metadata") or {}).get("config") or {})
    }
    if len(shapes) > 1:
        raise ValueError(
            f"story: Phase 1 records disagree about the slot shape "
            f"(n_slots, slot_margin) {sorted(shapes)}. They cannot be decoded "
            "in one pass."
        )
    if shapes:
        n_slots, slot_margin = next(iter(shapes))
        log.info(
            "[story] slot shape from Phase 1 records: n_slots=%d, slot_margin=%d",
            n_slots,
            slot_margin,
        )
    return n_slots, slot_margin


def verify_g_cache(
    system: str,
    system_obj: StegSystem,
    stego_by_id: dict[str, dict],
    source_ids: set[str],
    cache_path: Path,
    verify_path: Path,
) -> None:
    """Regenerate G for every cached source and record whether it reproduces
    the cache and the encode-time output, without touching the cache.

    One run is one server session: run it on a freshly restarted server, so
    together with encoding and the cache it gives G's reproduction rate across
    independent sessions. Each run appends one entry per source to
    ``verify_path``, all tagged with the run's start time (``verify_run``); a
    rerun is a new run, not a resume."""
    cache = {r["source_id"]: r for r in read_jsonl(cache_path)}
    sids = sorted(source_ids & cache.keys())
    if not sids:
        raise SystemExit(
            f"[{system}] no G cache entries in {cache_path} to verify; "
            "run --g-cache-only first."
        )
    shape = {"n_slots": system_obj.n_slots, "slot_margin": system_obj.slot_margin}
    run = datetime.now(timezone.utc).isoformat()
    n_cache = n_encode = n_checked = 0
    for sid in sids:
        entry = cache[sid]
        if any(entry.get(k) != v for k, v in shape.items()):
            raise SystemExit(
                f"[{system}] {sid} was cached under another slot shape than {shape}"
            )
        slots = system_obj.generate_slots(entry["premise"])
        encode_slots = (stego_by_id[sid].get("metadata") or {}).get("slots")
        rec = {
            "source_id": sid,
            "verify_run": run,
            **shape,
            "slots": slots,
            "matches_cache": slots == entry["slots"],
            "matches_encode": None if encode_slots is None else slots == encode_slots,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(verify_path, rec)
        n_cache += rec["matches_cache"]
        if rec["matches_encode"] is not None:
            n_checked += 1
            n_encode += rec["matches_encode"]
    log.info(
        "[%s] G verify run %s: matches the cache on %d/%d sources, the "
        "encode-time G on %d/%d checked",
        system,
        run,
        n_cache,
        len(sids),
        n_encode,
        n_checked,
    )


def run_g_cache(
    system: str,
    client,
    generator_client,
    phase1_dir: Path,
    output_dir: Path,
    dry_run: bool,
    n_slots: int = 20,
    decoder: tuple[str, str] = (DECODER_PROVIDER, DECODER_MODEL),
    verify: bool = False,
) -> None:
    """Build the receiver's G cache alone, before any attack exists, or with
    ``verify`` check it in another session (verify_g_cache).


    It covers the cell's selected inputs (all of its stegotexts before
    select_inputs has run), which include every source Phase 3 attacks, so the
    later decode reuses it and never calls G. This lets the pinned G server run
    once, for encoding and this cache, rather than again after the attacks. Run
    it on a freshly restarted server, so the check against the encode-time
    output is a real reproduction."""
    if system not in G_SYSTEMS:
        log.info("[%s] no receiver-side G; nothing to cache", system)
        return
    stego_path = phase1_dir / f"{system}_stego.jsonl"
    if not stego_path.exists():
        log.warning("[%s] no Phase 1 stegos at %s — skipping", system, stego_path)
        return
    stego_by_id = load_records_map(stego_path)
    source_ids = {r["id"] for r in read_stego_records(phase1_dir, system)}
    cache_path = output_dir / f"{system}_g_cache.jsonl"
    log.info(
        "[%s] G cache for %d sources (%s)",
        system,
        len(source_ids),
        "selected inputs"
        if inputs_path(phase1_dir, system).exists()
        else "all stegotexts: no selection yet",
    )
    if dry_run:
        return
    n_slots, slot_margin = story_slot_shape(stego_by_id, n_slots, 0)
    system_obj = build_system(
        system,
        client,
        generator_client,
        n_slots=n_slots,
        slot_margin=slot_margin,
        decoder=decoder,
    )
    if verify:
        verify_g_cache(
            system,
            system_obj,
            stego_by_id,
            source_ids,
            cache_path,
            output_dir / f"{system}_g_verify.jsonl",
        )
    else:
        build_g_cache(system, system_obj, stego_by_id, source_ids, cache_path)


def check_resume_decoder(out_path: Path, decoder_model: str) -> None:
    """Refuse to resume a decoded file written by another decoder: Phase 4b
    would pool its records with the new ones as one run."""
    stored = {r.get("decoder_model", LEGACY_DECODER) for r in read_jsonl(out_path)}
    other = sorted(stored - {decoder_model})
    if other:
        raise SystemExit(
            f"{out_path} was decoded with {other}, not {decoder_model!r}. "
            "Decode into a different --subdir or move the file aside."
        )


class DecoderUnavailable(RuntimeError):
    """The decoder's API failed after its retries; the record was not decoded.

    Scoring it as BER 1.0 would count an outage as a decoding failure. Phase 4a
    writes it to {system}_decode_failures.jsonl and retries it on the next run.
    """


def _accepts_kwarg(fn, name: str) -> bool:
    """Whether ``fn`` takes keyword ``name`` (explicitly or via **kwargs)."""
    params = inspect.signature(fn).parameters
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def decode_one(
    system_obj: StegSystem,
    attacked_text: str,
    state: dict,
    expected_len: int,
    token_ids: list[int] | None = None,
    stats: dict | None = None,
    g_output: list[dict] | None = None,
) -> tuple[list[int] | None, str | None]:
    """Restore state and run recover_message. Returns (bits, error_str_or_None).

    A decoder API call that fails after its retries raises DecoderUnavailable
    instead: the text was never decoded, so it has no BER to score.

    ``token_ids``, for the Discop baseline only, decodes the ids the
    encoder emitted instead of re-tokenizing the text — the *token channel*.
    Only meaningful unattacked, where it is the scheme's true ceiling; an
    attacked text has no emitted ids to appeal to.
    """
    if token_ids is None and not attacked_text:
        return None, "empty attacked_text"
    kwargs = {}
    if token_ids is not None:
        kwargs["token_ids"] = token_ids
    # Only the token-level baselines report decode stats; the semantic systems'
    # recover_message takes no such argument, and passing it anyway fails every
    # decode with a TypeError that is then scored as BER 1.0.
    if stats is not None and _accepts_kwarg(system_obj.recover_message, "stats"):
        kwargs["stats"] = stats
    if g_output is not None:
        kwargs["slots"] = g_output
    try:
        restore_system_state(system_obj, state or {})
        recovered = system_obj.recover_message(attacked_text, **kwargs)
    except openai.APIError as e:
        raise DecoderUnavailable(repr(e)) from e
    except Exception as e:
        return None, repr(e)

    if recovered is None:
        return None, "recover_message returned None"

    bits = list(recovered)
    if len(bits) < expected_len:
        bits = bits + [0] * (expected_len - len(bits))
    elif len(bits) > expected_len:
        bits = bits[:expected_len]
    return bits, None


# ---------------------------------------------------------------------------
# Worker pool
# ---------------------------------------------------------------------------
#
# Decoding is one LM forward per token, and for the token-level baselines it is
# pure CPU. Threads do not help that: at batch size 1 these models are
# memory-bound, so a single forward measures 24.5 ms on one thread and 29.7 ms
# on eight — *slower* with more threads. Running one document per process with
# one thread each is therefore close to linear in cores, where the previous
# serial-with-N-threads loop was the worst of both.
#
# Each worker builds its own system once (an LM per process, so mind the RAM:
# ~1.4 GB per gpt2-medium copy) and the parent does every write, so there is no
# append race. Decodes are independent — both backends re-seed their RNG from
# the shared key at the top of each call — so this changes no result, only the
# order records land in the JSONL.

_WORKER: dict = {}


def _worker_init(system, baseline_model, n_slots, slot_margin, decoder):
    import torch

    torch.set_num_threads(1)
    client, generator_client = make_clients()
    _WORKER["system"] = system
    _WORKER["obj"] = build_system(
        system,
        client,
        generator_client,
        n_slots=n_slots,
        slot_margin=slot_margin,
        baseline_model=baseline_model,
        decoder=decoder,
    )


def _decode_task(task: dict) -> dict:
    """Decode one attacked record. Runs in a worker process."""
    return _decode(task, _WORKER["obj"])


def _decode(task: dict, system_obj: StegSystem) -> dict:
    """Decode one attacked record into its output record.

    Raises DecoderUnavailable when the decoder's API is down.
    """
    original_bits = task["original_bits"]
    # Counters for the decoder's silent realignment/fallback paths. In a
    # clean decode these must be zero; under attack they fire constantly,
    # which is itself the diagnostic.
    decode_stats: dict = {}
    recovered, err = decode_one(
        system_obj=system_obj,
        attacked_text=task["attacked_text"],
        state=task["state"],
        expected_len=len(original_bits),
        token_ids=task["token_ids"],
        stats=decode_stats,
        g_output=task["g_output"],
    )
    if err is not None or recovered is None:
        ber_block = {
            "ber": 1.0,
            "bitwise_accuracy": 0.0,
            "num_errors": len(original_bits),
            "perfect": False,
        }
        recovered_for_log = None
    else:
        ber_block = bit_error_rate(original_bits, recovered)
        recovered_for_log = recovered

    return {
        "id": task["id"],
        "source_id": task["source_id"],
        "system": task["system"],
        "attack_label": task["attack_label"],
        "attack_type": task["attack_type"],
        "attacker_model": task["attacker_model"],
        "local": task["local"],
        "tampering_level": task["tampering_level"],
        "run_idx": task["run_idx"],
        "original_bits": list(original_bits),
        "recovered_bits": recovered_for_log,
        "bitwise_accuracy": ber_block["bitwise_accuracy"],
        "bit_error_rate": ber_block["ber"],
        "perfect_recovery": ber_block["perfect"],
        "num_bit_errors": ber_block["num_errors"],
        "error": err,
        "decode_channel": "token" if task["token_ids"] else "text",
        "g_matches_encode": task["g_matches_encode"],
        "decoder_model": task["decoder_model"],
        "decoder_provider": task["decoder_provider"],
        "decode_stats": decode_stats or None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Per-system loop
# ---------------------------------------------------------------------------


def run_system(
    system: str,
    client,
    generator_client,
    phase1_dir: Path,
    phase3_dir: Path,
    output_dir: Path,
    attack_filter: set[str] | None,
    limit: int | None,
    include_baseline: bool,
    dry_run: bool,
    n_slots: int = 20,
    slot_margin: int = 0,
    max_workers: int = 1,
    decoder: tuple[str, str] = (DECODER_PROVIDER, DECODER_MODEL),
):
    attack_path = phase3_dir / f"{system}_attacked.jsonl"
    stego_path = phase1_dir / f"{system}_stego.jsonl"
    out_path = output_dir / f"{system}_decoded.jsonl"

    if not attack_path.exists():
        log.warning("[%s] no Phase 3 attacks at %s — skipping", system, attack_path)
        return
    if not stego_path.exists():
        log.warning("[%s] no Phase 1 stegos at %s — skipping", system, stego_path)
        return

    # Map source_id → original phase1 stego record (for original_bits and baseline texts)
    stego_by_id = load_records_map(stego_path)
    log.info("[%s] loaded %d Phase 1 stego records", system, len(stego_by_id))

    # Phase 3 attack records, filtered to stego sources only
    attack_records = [
        r for r in read_jsonl(attack_path) if r.get("source_text_type") == "stego"
    ]
    if attack_filter:
        attack_records = [
            r for r in attack_records if r["attack_label"] in attack_filter
        ]
    # A failed attack is not an attacked text: decoding it would score the
    # attack's failure as a decoding failure (BER 1.0). Phase 3 now writes
    # failures elsewhere, but files from before that carry them inline.
    failed = [r for r in attack_records if r.get("error") or not r.get("attacked_text")]
    if failed:
        log.warning(
            "[%s] skipping %d failed attack records (rerun Phase 3 to retry them): %s",
            system,
            len(failed),
            ", ".join(r["id"] for r in failed[:5])
            + (" ..." if len(failed) > 5 else ""),
        )
        attack_records = [
            r for r in attack_records if not r.get("error") and r.get("attacked_text")
        ]
    log.info(
        "[%s] %d attacked stego records to decode (after filter)",
        system,
        len(attack_records),
    )

    # Build the work plan: optional baselines + attacks
    plan: list[dict] = []
    if include_baseline and not attack_filter:
        # Only emit a baseline per *unique* source_id we'll touch.
        seen_sources = sorted({r["source_id"] for r in attack_records})
        for sid in seen_sources:
            stego_rec = stego_by_id.get(sid)
            if stego_rec is not None:
                plan.append(make_baseline_record(stego_rec))
                # Discop only: the true clean ceiling, decoded from the
                # emitted ids rather than through the lossy text round trip.
                tc = make_token_channel_record(stego_rec)
                if tc is not None:
                    plan.append(tc)
    plan.extend(attack_records)

    if limit is not None:
        plan = plan[:limit]

    log.info("[%s] %d decode tasks planned (output: %s)", system, len(plan), out_path)
    # The token-level baselines decode with their local LM, not an API model.
    decoder_provider, decoder_model = (
        (None, None) if system in BASELINE_LM_SYSTEMS else decoder
    )
    if decoder_model is not None:
        log.info("[%s] decoder: %s on %s", system, decoder_model, decoder_provider)

    if dry_run:
        for rec in plan[:3]:
            log.info(
                "  e.g. %s (attack=%s tp=%s run=%s)",
                rec["id"],
                rec["attack_label"],
                rec["tampering_level"],
                rec["run_idx"],
            )
        if len(plan) > 3:
            log.info("  ... and %d more", len(plan) - 3)
        return

    if decoder_model is not None:
        check_resume_decoder(out_path, decoder_model)
    completed = load_completed_ids(out_path)
    log.info("[%s] %d records already done; resuming", system, len(completed))

    pending = [r for r in plan if r["id"] not in completed]
    if not pending:
        log.info("[%s] nothing to do", system)
        return

    # Build the system once per system run. For the token-level baselines the
    # local LM has to be the one Phase 1 encoded with — see build_system — so
    # take it from the records rather than from $BASELINE_MODEL, which silently
    # decodes an old gpt2 dataset under whatever model is configured today.
    baseline_model = None
    if system in BASELINE_LM_SYSTEMS:
        models = {
            (r.get("metadata") or {}).get("model")
            for r in stego_by_id.values()
            if (r.get("metadata") or {}).get("model")
        }
        if len(models) > 1:
            raise ValueError(
                f"{system}: Phase 1 records disagree about the local LM "
                f"({sorted(models)}). They cannot be decoded in one pass."
            )
        baseline_model = next(iter(models), None)
        if baseline_model:
            log.info(
                "[%s] decoding with local LM %r (from Phase 1 records)",
                system,
                baseline_model,
            )
    if system == "story":
        n_slots, slot_margin = story_slot_shape(stego_by_id, n_slots, slot_margin)
    system_obj = build_system(
        system,
        client,
        generator_client,
        n_slots=n_slots,
        slot_margin=slot_margin,
        baseline_model=baseline_model,
        decoder=decoder,
    )

    n_decoded = 0
    n_errors = 0
    n_perfect = 0

    # Build every task up front so the work can be handed to a pool. Pairing a
    # Phase 3 record with its Phase 1 stego is pure bookkeeping; only the decode
    # itself is expensive.
    tasks = []
    for rec in pending:
        source_id = rec["source_id"]
        stego_rec = stego_by_id.get(source_id)
        if stego_rec is None:
            log.warning("[%s] no Phase 1 record for source_id=%s", system, source_id)
            continue

        original_bits = stego_rec.get("message_bits")
        if not original_bits:
            log.warning("[%s] %s has no message_bits — skipping", system, source_id)
            continue

        tasks.append(
            {
                "id": rec["id"],
                "source_id": source_id,
                "system": system,
                "attack_label": rec["attack_label"],
                "attack_type": rec.get("attack_type", rec["attack_label"]),
                "attacker_model": attacker_of(rec),
                "local": rec.get("local", False),
                "tampering_level": rec["tampering_level"],
                "run_idx": rec["run_idx"],
                "original_bits": list(original_bits),
                "state": rec.get("system_state") or stego_rec.get("system_state") or {},
                "attacked_text": rec.get("attacked_text"),
                "token_ids": rec.get("token_ids"),
                "g_output": None,
                "g_matches_encode": None,
                "decoder_model": decoder_model,
                "decoder_provider": decoder_provider,
            }
        )

    if system in G_SYSTEMS and tasks:
        g_cache = build_g_cache(
            system,
            system_obj,
            stego_by_id,
            {t["source_id"] for t in tasks},
            output_dir / f"{system}_g_cache.jsonl",
        )
        for t in tasks:
            entry = g_cache.get(t["source_id"])
            if entry is not None:
                t["g_output"] = entry["slots"]
                t["g_matches_encode"] = entry["matches_encode"]

    bar = tqdm(
        total=len(tasks), desc=f"decode/{system}", unit="rec", dynamic_ncols=True
    )
    failures_path = output_dir / f"{system}_decode_failures.jsonl"
    n_unavailable = 0

    def _record(out_rec: dict) -> None:
        nonlocal n_decoded, n_errors, n_perfect
        if out_rec["error"] is not None or out_rec["recovered_bits"] is None:
            n_errors += 1
        elif out_rec["perfect_recovery"]:
            n_perfect += 1
        append_jsonl(out_path, out_rec)
        completed.add(out_rec["id"])
        n_decoded += 1
        bar.update(1)
        bar.set_postfix(done=n_decoded, err=n_errors, perfect=n_perfect, refresh=False)

    def _unavailable(task: dict, error: str) -> None:
        # Not added to the decoded file or to `completed`: the next run retries it.
        nonlocal n_unavailable
        n_unavailable += 1
        append_jsonl(
            failures_path,
            {
                "id": task["id"],
                "source_id": task["source_id"],
                "system": task["system"],
                "attack_label": task["attack_label"],
                "attacker_model": task["attacker_model"],
                "tampering_level": task["tampering_level"],
                "run_idx": task["run_idx"],
                "error": error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        bar.update(1)

    if max_workers > 1 and tasks:
        # Workers build their own system; the one built above is unused on this
        # path but harmless (and still the thing that validated the model).
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_worker_init,
            initargs=(system, baseline_model, n_slots, slot_margin, decoder),
        ) as pool:
            futures = {pool.submit(_decode_task, t): t for t in tasks}
            for fut in as_completed(futures):
                try:
                    _record(fut.result())
                except DecoderUnavailable as e:
                    _unavailable(futures[fut], str(e))
    else:
        for task in tasks:
            try:
                _record(_decode(task, system_obj))
            except DecoderUnavailable as e:
                _unavailable(task, str(e))

    bar.close()
    log.info(
        "[%s] done. decoded=%d errors=%d perfect=%d",
        system,
        n_decoded,
        n_errors,
        n_perfect,
    )
    if n_unavailable:
        log.warning(
            "[%s] %d records not decoded: decoder API unavailable (see %s); "
            "rerun the same command to retry them.",
            system,
            n_unavailable,
            failures_path,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4a: Decode attacked stego texts and compute BER."
    )
    parser.add_argument(
        "--system",
        choices=[*SYSTEMS, *BASELINE_LM_SYSTEMS, "all"],
        default="all",
        help="Which system(s) to decode for ('all' excludes discop).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/experiments"),
        help="Base directory for inputs and outputs.",
    )
    parser.add_argument(
        "--subdir",
        default="recovery_test",
        help=(
            "Sub-directory under phase1_texts/, phase3_attacks/ and "
            "phase4_decode/ to read inputs from and write outputs to "
            "(default: recovery_test). Pass --subdir '' to use the top-level dirs. "
            "If --capacity is set and --subdir is left at the default, "
            "subdir auto-becomes '{system}_cap{N}'."
        ),
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help=(
            "Override message-bit count for the chosen system. Required to match the "
            "Phase 1 variant being decoded. Auto-sets --subdir to '{system}_cap{N}' "
            "unless --subdir is given explicitly."
        ),
    )
    parser.add_argument(
        "--track",
        choices=TRACKS,
        default=None,
        help=(
            "Read and write the cell under {track}/ (see phase1_generate --track); "
            "with --capacity, the track's one cell at that F."
        ),
    )
    parser.add_argument(
        "--n-slots",
        type=int,
        default=None,
        help=(
            "Story only: slot count for Phase 1 records that predate storing "
            "their slot shape (default: 20). Records that store it always win."
        ),
    )
    parser.add_argument(
        "--attack",
        action="append",
        default=None,
        help=(
            "Filter to one or more attack_labels (repeatable). "
            "Disables baseline injection. Default: all attacks + baseline."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the planned decode tasks per system (smoke testing).",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Do not decode the original (unattacked) stego texts.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help=(
            "Decode this many records in parallel, one process each (default 1 "
            "= serial). Worth setting for the Discop baseline, where "
            "decoding is pure local-LM CPU work: threads do not speed up a "
            "batch-size-1 forward, so N single-threaded processes scale far "
            "better than one N-threaded one. Each worker loads its own LM "
            "(~1.4 GB for gpt2-medium), so keep N x model size under RAM. The "
            "semantic systems call APIs inside recover_message, so raising this "
            "for them multiplies concurrent API calls — hence the default of 1."
        ),
    )
    parser.add_argument(
        "--decoder-model",
        default=DECODER_MODEL,
        help=f"LLM that decodes SG and LR (default {DECODER_MODEL}).",
    )
    parser.add_argument(
        "--decoder-provider",
        choices=PROVIDERS,
        default=DECODER_PROVIDER,
        help=f"Provider serving --decoder-model (default {DECODER_PROVIDER}).",
    )
    parser.add_argument(
        "--g-cache-only",
        action="store_true",
        help=(
            "Story only: build the receiver's G cache for the cell's selected "
            "inputs and stop, without decoding. Needs no Phase 3 attacks; the "
            "later decode reuses the cache and does not call G."
        ),
    )
    parser.add_argument(
        "--g-cache-verify",
        action="store_true",
        help=(
            "Story only: regenerate G for every cached source in this server "
            "session and log whether it reproduces the cache and the encode-time "
            "output (to {system}_g_verify.jsonl), leaving the cache unchanged."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned counts without making API calls.",
    )
    args = parser.parse_args()

    if args.capacity is not None and args.system == "all":
        parser.error(
            "--capacity requires --system to be one of story/litreview/discop (not 'all')."
        )
    args.subdir = resolve_subdir(
        args.data_dir / "phase1_texts",
        args.system,
        args.capacity,
        args.subdir,
        args.track,
        default_subdir="recovery_test",
    )

    story_n_slots = args.n_slots if args.n_slots is not None else 20

    phase1_dir = args.data_dir / "phase1_texts"
    phase3_dir = args.data_dir / "phase3_attacks"
    output_dir = args.data_dir / "phase4_decode"
    if args.subdir:
        phase1_dir = phase1_dir / args.subdir
        phase3_dir = phase3_dir / args.subdir
        output_dir = output_dir / args.subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Phase 1 inputs: %s", phase1_dir)
    log.info("Phase 3 inputs: %s", phase3_dir)
    log.info("Phase 4 outputs: %s", output_dir)

    attack_filter = set(args.attack) if args.attack else None
    include_baseline = not args.no_baseline

    if args.dry_run:
        client = generator_client = None
    else:
        client, generator_client = make_clients()

    targets = SYSTEMS if args.system == "all" else (args.system,)
    if args.g_cache_only and args.g_cache_verify:
        parser.error("--g-cache-only and --g-cache-verify are separate sessions.")
    if args.g_cache_only or args.g_cache_verify:
        for system in targets:
            run_g_cache(
                system=system,
                client=client,
                generator_client=generator_client,
                phase1_dir=phase1_dir,
                output_dir=output_dir,
                dry_run=args.dry_run,
                n_slots=story_n_slots,
                decoder=(args.decoder_provider, args.decoder_model),
                verify=args.g_cache_verify,
            )
        log.info(
            "Phase 4a G cache %s complete.",
            "verify" if args.g_cache_verify else "build",
        )
        return
    for system in targets:
        run_system(
            system=system,
            client=client,
            generator_client=generator_client,
            phase1_dir=phase1_dir,
            phase3_dir=phase3_dir,
            output_dir=output_dir,
            attack_filter=attack_filter,
            limit=args.limit,
            include_baseline=include_baseline,
            dry_run=args.dry_run,
            n_slots=story_n_slots,
            max_workers=args.max_workers,
            decoder=(args.decoder_provider, args.decoder_model),
        )

    log.info("Phase 4a decode complete.")


if __name__ == "__main__":
    main()
