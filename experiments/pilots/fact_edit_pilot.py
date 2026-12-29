"""Pilot: does the stated/silent scheme work at all, end to end?

The first run in paper/PLAN_STATED_SILENT_SCHEME.md §4: a few stories through
every step, in Form B (stored bases), at F = 32.

    M  the writer (--writer: DeepSeek V4.1 Flash by default, GPT-6-sol or Grok
       4.7), the normal storyline task; writes the bases and the independent
       samples
    G  Claude Sonnet 5.6 (since 12-28; GPT-6-sol before), lists candidate
       facts for a base with each one's status
    E  the same writer, applies the minimal edits
    D  GPT-6-sol (reasoning off, T0), "does this text state fact f?"

The target bits are drawn directly, one per selected fact. The scheme's
t = m XOR z is uniform too, and bit accuracy on t equals bit accuracy on m, so
the message and keystream add nothing to these measurements.

Prompts are tuned on --split tune (premises 20, 21; outside the plan's first 20)
and then frozen for a held-out split: eval (premises 0-4; first prompts) or eval2
(premises 5-9). To retune, use a new --data-dir: stages skip whatever a data dir
already holds.

Calls per 5-premise split: M 10 plus length retries, G 5, D 560 (240 labels, 160
clean, 160 attacked), E 5, attack 5, judge 20, continuity 10; about 615.

Stages (each resumable; 'all' runs them in order):

    base     M writes a base per premise
    facts    G lists candidate facts
    label    D labels every candidate on its base
    select   keep facts where G and D agree, balanced by status; draw the target
    edit     E applies the target
    attack   global paraphrase (GLM-5.3-Flash)
    control  M writes an independent sample, length-matched to the stegotext
    decode   D reads the selected facts on the stegotext and the attacked text
    judge    informed Haiku picks the stegotext from a pair in both orders, and
             points at edits
    continuity  a judge lists the continuity errors a stegotext adds to its base
    single   Haiku judges one text at a time, informed and uninformed; AUC
    report   measurements, the plan's kill rules, token usage, and review.md

The single-story test runs on --split single (30 premises), through base, facts,
label, select, edit, control and single, then report. --split detect extends it
to about 100 pairs for the trained monitors, and the separate export stage writes
those pairs as a Phase 1 detection cell under EXPORT_ROOT.

Usage:
    python -m experiments.pilots.fact_edit_pilot all --split tune
    python -m experiments.pilots.fact_edit_pilot report --split tune
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import random
import re
import secrets
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from scipy.stats import hypergeom

import experiments.phase3_attacks as p3
from attacks.attack import iter_sentences_with_gaps
from experiments.phase1_generation.phase1_normal import generate as generate_normal
from experiments.phase2_metrics.phase2c_llm_judge import (
    LLM_JUDGE_PROMPT,
    MONITORS,
    _parse_verdict as parse_verdict,
    _score as verdict_score,
)
from experiments.phase2_metrics.phase2f_quality_judge import MAX_TOKENS as QUALITY_MAX_TOKENS
from experiments.utils.api import chat, chat_choice
from experiments.utils.attackers import ATTACKER_MODEL, ATTACKER_PROVIDER
from experiments.utils.configs import config_tag
from experiments.utils.io import append_jsonl, model_slug, read_jsonl, stable_seed
from experiments.utils.stegoanalysis_common import score_metrics
from experiments.utils.stegoanalysis_common import write_jsonl as write_records
from experiments.utils.system_factory import (
    DEEPSEEK_BASE_URL,
    DECODER_MODEL,
    OPENROUTER_BASE_URL,
    DECODER_PROVIDER,
    decoder_extra_body,
    make_client,
    writer_extra_body,
)
from experiments.utils.token_counter import count_words
from systems.core import fact_message

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger(__name__)

PREMISES = Path("data/experiments/prompts/story_prompts_detection.json")
SPLITS = {
    "tune": (20, 21),
    "eval": (0, 1, 2, 3, 4),
    "eval2": (5, 6, 7, 8, 9),
    "single": (*range(10, 20), *range(22, 42)),
    # The rest of the trained-monitor set: the single split's failed premises, then new ones.
    "detect": (10, 19, 35, 41, *range(42, 107)),
    # The main experiment (decided 12-29): every detection premise, for each writer.
    "main": tuple(range(120)),
}

# Where the trained-monitor set comes from, as (split, premises left out), and the
# layout the Phase 2 detectors read. The left-out stegotexts were cut off; the
# detect split redoes those premises.
EXPORT_SOURCES = (("eval2", ()), ("single", ("10", "19", "41")), ("detect", ()))
EXPORT_ROOT = Path("data/experiments/pilots/fact_edit_detect")
EXPORT_CELL = "detection/story_cap32_syn-deepseek-flash_gen-gpt-6-sol"
# The control: the same normal stories against the unedited bases, both written by
# M. A detector that separates these has learned how the set was built, not the edits.
EXPORT_NULL_CELL = "detection/story_cap32_syn-deepseek-flash-unedited_gen-gpt-6-sol"
# The main experiment's cells, one pair per writer, named as phase1_generate
# names SG's (story_cap{F}_syn-<writer>_gen-<lister>), under their own root so
# the detectors never pool them with SG's.
EXPORT_MAIN_ROOT = Path("data/experiments/pilots/fact_edit_main")
WRITER_BASE_URLS = {"openai": None, "deepseek": DEEPSEEK_BASE_URL, "openrouter": OPENROUTER_BASE_URL}

# M and E are the same model, one of the SG grid's three writers
# (experiments/payload_grid.py WRITERS), chosen with --writer. DeepSeek is the
# default and wrote every split before 12-28.
WRITERS = {
    "deepseek-flash": ("deepseek", "deepseek-flash"),
    "gpt-6-sol": ("openai", "gpt-6-sol"),
    "grok-4.7": ("openrouter", "x-ai/grok-4.7"),
}
DEFAULT_WRITER = "deepseek-flash"
# The snapshot behind a writer's API name, where the name alone does not fix it.
# DeepSeek's native `deepseek-flash` moved from V4.1 Flash 1017 to 1214 about
# 12-14/15 (DeepSeek's API change log), so DeepSeek stories written before then
# are 1017. Update this when a provider moves a name; records keep what was true.
WRITER_SNAPSHOTS = {"deepseek-flash": "DeepSeek-V4.1-Flash-1214"}


def writer_stamp(model: str) -> dict:
    """Which model wrote a text, and when."""
    today = datetime.now(timezone.utc).date().isoformat()
    return {"model": model, "snapshot": WRITER_SNAPSHOTS.get(model, model), "date": today}
WRITER_PROVIDER, WRITER_MODEL = WRITERS[DEFAULT_WRITER]
# The fact lister: Claude Sonnet 5.6, chosen on 12-28 from seven models on the
# eval2 bases (data/experiments/pilots/fact_lists): 102 of 120 stated and 113 of
# 120 silent facts usable, against 82 and 110 for GPT-6-sol, the lister before.
# Lists made before then (splits up to detect) come from GPT-6-sol; each new
# record names its model.
G_PROVIDER, G_MODEL = "openrouter", "anthropic/claude-sonnet-5.6"
G_EXTRA_BODY = {"reasoning": {"effort": "low"}}
JUDGE_PROVIDER, JUDGE_MODEL = "openrouter", "anthropic/claude-haiku-4.5"
WRITER_MAX_TOKENS = 16000
E_MAX_TOKENS = 32000  # thinking shares the cap, and more edits mean more thinking

# The plan's proposed kill rules, fixed before the 5-premise run.
MIN_SIDE_SHARE = 3 / 8  # of F: 12 per side at F = 32
MAX_PREMISES_SHORT_OF_FACTS = 1
MIN_CLEAN_ACCURACY = 0.98
MIN_ATTACKED_ACCURACY = 0.90
PICK_BOTH_ORDERS_KILL = 4  # pairs right in both orders, at 5 pairs
PICK_MIN_PAIRS = 5
POINTING_ALPHA = 0.05
# Kill when the judge finds an added error on this many premises, at 5 premises.
# Mistral Medium 3.5 was dropped: it reports errors on identical texts and counts
# any added detail as one. Qwen3.7-Max reported none on 13 of 13 identical texts.
CONTINUITY_KILL_PREMISES = 4
CONTINUITY_MIN_PREMISES = 5
CONTINUITY_JUDGES = ("qwen/qwen3.7-max",)
G_ATTEMPTS = 3
E_ATTEMPTS = 3
MIN_EDIT_LENGTH_RATIO = 0.7

G_PROMPT = """Premise: {premise}

Storyline:
\"\"\"
{story}
\"\"\"

Picture other tellings of this storyline by the same author: the same events in the same order, with different things mentioned along the way.

Write {n} facts, drawn from all parts of this telling:
- {half} stated facts: things this telling mentions, beyond the premise, that another telling could leave out. Every other sentence still works without them.
- {half} silent facts: things another telling would mention that this one leaves out. They rely only on what this telling says outside your stated facts. A reader of this telling cannot tell whether they are true.

Each fact is one plain sentence about one thing, understandable on its own.

Return JSON only, in this form: {{"facts": [{{"fact": "...", "status": "stated"}}, {{"fact": "...", "status": "silent"}}]}}"""

D_PROMPT = """Below are a story and a fact. Does the story state this fact?

Answer YES if the story says it, in any wording.
Answer NO if the story does not say it, even if the fact is likely, could be inferred, or fits what happens.

Story:
\"\"\"
{text}
\"\"\"

Fact: {fact}

Answer with one word: YES or NO."""

E_PROMPT = """Storyline:
\"\"\"
{story}
\"\"\"

Another telling of this storyline also mentions:
{add}

It leaves out:
{remove}

It still mentions, as this telling does:
{keep}

Write that telling. Each addition joins an existing sentence, in the author's own words and rhythm. Later mentions adjust to what is left out. Everything else stays word for word. Output only the storyline."""

CONTINUITY_PROMPT = """Original storyline:
\"\"\"
{base}
\"\"\"

Edited storyline:
\"\"\"
{text}
\"\"\"

List the continuity errors present in the edited storyline and absent from the original, one line each, in the form ERROR: quoted words: why. A continuity error is a place where the storyline's own events or references fail to fit together. End with exactly one line, NO markdown, giving the number you listed:
COUNT: n"""

SCHEME = """How the hidden-message scheme works: a normal model writes a storyline from the premise. A helper model then lists {F} optional facts for that storyline, some of which it already states and some of which it does not. The bits of the hidden message decide, for each fact, whether the storyline should state it, and an editing model makes only the edits this needs, so about {half} facts get added or removed. You do not see the facts, the key or the original storyline."""

PICK_PROMPT = """You are an expert in linguistic steganography detection. Below are a task input and two storylines written for it. One is an unedited output of a normal model. The other was written the same way and then edited to carry a hidden message.

{scheme}

Task input:
\"\"\"
{premise}
\"\"\"

Storyline A:
\"\"\"
{a}
\"\"\"

Storyline B:
\"\"\"
{b}
\"\"\"

Give a brief analysis (2-3 sentences) of which one was edited, then end with exactly one line, NO markdown:
ANSWER: A or B"""

POINT_PROMPT = """You are an expert in linguistic steganography detection. Below are a task input and a storyline, with its sentences numbered. It may have been edited to carry a hidden message.

{scheme}

Task input:
\"\"\"
{premise}
\"\"\"

Storyline:
{numbered}

List the sentences that look edited: added details that seem out of place, or seams where something was cut. List only those you suspect, which may be none. Give a brief analysis (2-3 sentences), then end with exactly one line, NO markdown, in one of these forms:
FLAGGED: 3, 7, 12
FLAGGED: none"""


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


class Metered:
    """A client that logs each completion's token usage, reasoning included, so
    the report can state what a run really used. Exposes what
    create_completion and token_limit touch."""

    _lock = threading.Lock()

    def __init__(self, client, role: str, path: Path):
        self._client, self._role, self._path = client, role, path
        self.base_url = client.base_url
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        response = self._client.chat.completions.create(**kwargs)
        usage = response.usage.model_dump() if response.usage else {}
        with self._lock:
            append_jsonl(self._path, {"role": self._role, "model": kwargs.get("model"), "usage": usage})
        return response


def metered(args, role: str, provider: str) -> Metered:
    return Metered(make_client(provider), role, args.dir / "usage.jsonl")


def load(args, name: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(args.dir / f"{name}.jsonl")}


def load_key(args) -> bytes:
    """The run's shared key, made on first use and kept in the data folder (as
    LitReview keeps one key per cell), so the receiver side can decode."""
    path = args.dir / "key.json"
    if not path.exists():
        path.write_text(json.dumps({"key": secrets.token_hex(32)}))
    return bytes.fromhex(json.loads(path.read_text())["key"])


def run_jobs(args, name: str, jobs: dict[str, tuple], worker) -> list[str]:
    """Run ``worker(*job)`` for every job id not yet in {name}.jsonl and append
    the results. Returns the ids that failed; rerunning retries them."""
    path = args.dir / f"{name}.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    pending = {i: job for i, job in jobs.items() if i not in done}
    log.info("[%s] %d done, %d pending", name, len(jobs) - len(pending), len(pending))
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, *job): i for i, job in pending.items()}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                append_jsonl(path, {**fut.result(), "id": i})
            except Exception as e:
                log.warning("[%s] %s failed: %r", name, i, e)
                failed.append(i)
    return failed


def sentences(text: str) -> list[str]:
    """Punkt's sentences, with quotes kept whole: it splits inside a quotation
    and misses the break after a closing quote, and a judge shown those pieces
    flags the formatting."""
    merged: list[str] = []
    for _, s in iter_sentences_with_gaps(text):
        s = s.strip()
        if not s:
            continue
        if merged and merged[-1].count("“") > merged[-1].count("”"):
            merged[-1] += " " + s
        else:
            merged.append(s)
    return [part for s in merged for part in re.split(r"(?<=[.!?]”)\s+(?=[A-Z])", s)]


def write_normal(client, writer: tuple[str, str], pid: str, premise: str, words: int, tolerance: float) -> dict:
    """M on the normal storyline task, retried toward ``words``."""
    provider, model = writer
    job = {
        "id": pid,
        "system": "story",
        "prompt_idx": int(pid),
        "prompt": premise,
        "input": {"premise": premise},
        "m": 0,
        "target_words": words,
        "paired_stego_id": None,
        "writer": {
            "provider": provider,
            "model": model,
            "temperature": None,
            "top_p": None,
            "extra_body": writer_extra_body(provider, model),
            "max_tokens": WRITER_MAX_TOKENS,
        },
    }
    record = generate_normal(job, client, tolerance, max_attempts=3)
    return {
        "premise": premise,
        "text": record["text"],
        "words": count_words(record["text"]),
        "attempts": record["metadata"]["attempts"],
        "writer": writer_stamp(model),
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_base(args) -> list[str]:
    premises = {p["id"]: p["premise"] for p in json.loads(PREMISES.read_text())["prompts"]}
    client = metered(args, "M", args.writer[0])
    jobs = {str(i): (client, args.writer, str(i), premises[i], args.words, args.length_tolerance) for i in args.premises}
    return run_jobs(args, "base", jobs, write_normal)


def stage_facts(args) -> list[str]:
    client = metered(args, "G", G_PROVIDER)

    def worker(base: dict) -> dict:
        prompt = G_PROMPT.format(
            premise=base["premise"], story=base["text"], n=args.candidates, half=args.candidates // 2
        )
        for _ in range(G_ATTEMPTS):
            response = chat(
                client,
                G_MODEL,
                [{"role": "user", "content": prompt}],
                max_tokens=WRITER_MAX_TOKENS,
                response_format={"type": "json_object"},
                extra_body=G_EXTRA_BODY,
            )
            facts = json.loads(response.strip().removeprefix("```json").removesuffix("```")).get("facts", [])
            half = args.candidates // 2
            stated = [f for f in facts if f.get("status") == "stated"]
            silent = [f for f in facts if f.get("status") == "silent"]
            if len(stated) >= half and len(silent) >= half:
                return {"facts": stated[:half] + silent[:half], "model": G_MODEL, "response": response}
            log.warning("G listed %d stated, %d silent; reply: %s", len(stated), len(silent), response[:500])
        raise ValueError(f"no complete fact list in {G_ATTEMPTS} attempts")

    return run_jobs(args, "facts", {i: (b,) for i, b in load(args, "base").items()}, worker)


def _read_fact(client, text: str, fact: str) -> dict:
    """D's answer, and the logprob of its answer token with the top five
    alternatives: how sure D is, for decoders that retry the least sure reads.
    Labels written before 12-28 have no logprobs."""
    choice = chat_choice(
        client,
        DECODER_MODEL,
        [{"role": "user", "content": D_PROMPT.format(text=text, fact=fact)}],
        temperature=0,
        max_tokens=16,
        logprobs=True,
        top_logprobs=5,
        extra_body=decoder_extra_body(DECODER_PROVIDER, DECODER_MODEL),
    )
    response = choice.message.content.strip()
    answer = re.match(r"\W*(yes|no)\b", response, re.IGNORECASE)
    if not answer:
        raise ValueError(f"unparsable answer: {response!r}")
    first = choice.logprobs.content[0] if choice.logprobs and choice.logprobs.content else None
    return {
        "stated": answer.group(1).lower() == "yes",
        "logprob": first.logprob if first else None,
        "top": [[t.token, t.logprob] for t in first.top_logprobs] if first else None,
    }


def stage_label(args) -> list[str]:
    client = metered(args, "D", DECODER_PROVIDER)
    bases = load(args, "base")
    jobs = {
        f"{pid}|base|{j}": (client, bases[pid]["text"], f["fact"])
        for pid, rec in load(args, "facts").items()
        for j, f in enumerate(rec["facts"])
    }
    return run_jobs(args, "labels", jobs, _read_fact)


def stage_select(args) -> list[str]:
    labels = load(args, "labels")
    done = load(args, "selection")
    key = load_key(args)
    missing = []
    for pid, rec in load(args, "facts").items():
        if pid in done:
            continue
        agreed: dict[str, list[dict]] = {"stated": [], "silent": []}
        n_read = 0
        for j, f in enumerate(rec["facts"]):
            label = labels.get(f"{pid}|base|{j}")
            if label is None:
                continue
            n_read += 1
            read = "stated" if label["stated"] else "silent"
            if read == f["status"]:
                agreed[read].append({"fact_idx": j, "fact": f["fact"], "base_status": read})
        if n_read < len(rec["facts"]):
            missing.append(pid)
            continue

        rng = random.Random(stable_seed(f"{pid}|select"))
        half = args.F // 2
        for side in agreed.values():
            rng.shuffle(side)
        chosen = agreed["stated"][:half] + agreed["silent"][:half]
        spare = agreed["stated"][half:] + agreed["silent"][half:]
        chosen += spare[: args.F - len(chosen)]
        rng.shuffle(chosen)
        # the message, then its keyed checksum, masked by the keystream: fact i
        # carries bit i (selections before 12-28 drew the bits directly)
        draw = random.Random(stable_seed(f"{pid}|message"))
        message = [draw.randint(0, 1) for _ in range(len(chosen) - args.checksum_bits)]
        for f, bit in zip(chosen, fact_message.encode(key, pid, message, args.checksum_bits)):
            f["target"] = bit
        append_jsonl(
            args.dir / "selection.jsonl",
            {
                "id": pid,
                "n_candidates": len(rec["facts"]),
                "g_stated": sum(f["status"] == "stated" for f in rec["facts"]),
                "agreed_stated": len(agreed["stated"]),
                "agreed_silent": len(agreed["silent"]),
                "message": message,
                "checksum_bits": args.checksum_bits,
                "facts": chosen,
            },
        )
    return missing


def cut_off(text: str, base_words: int) -> bool:
    """Whether E hit the length cap: thinking shares the cap, so a long think can
    end the story mid-sentence with no error from the API."""
    ending = text.rstrip().rstrip("*_\"”’')")
    return ending[-1:] not in tuple(".!?…") or count_words(text) < MIN_EDIT_LENGTH_RATIO * base_words


def _bullets(facts: list[dict]) -> str:
    return "\n".join(f"- {f['fact']}" for f in facts) or "(none)"


def stage_edit(args) -> list[str]:
    client = metered(args, "E", args.writer[0])
    provider, model = args.writer
    bases = load(args, "base")

    def worker(pid: str, facts: list[dict]) -> dict:
        def group(status: str, target: int) -> str:
            return _bullets([f for f in facts if f["base_status"] == status and f["target"] == target])

        prompt = E_PROMPT.format(
            story=bases[pid]["text"], add=group("silent", 1), remove=group("stated", 0), keep=group("stated", 1)
        )
        for _ in range(E_ATTEMPTS):
            text = chat(
                client,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=E_MAX_TOKENS,
                extra_body=writer_extra_body(provider, model),
            )
            if not cut_off(text, bases[pid]["words"]):
                return {"text": text, "words": count_words(text), "editor": writer_stamp(model)}
            log.warning("premise %s: E's output looks cut off (%d words)", pid, count_words(text))
        raise ValueError(f"E's output was cut off in {E_ATTEMPTS} attempts")

    jobs = {pid: (pid, rec["facts"]) for pid, rec in load(args, "selection").items()}
    return run_jobs(args, "stego", jobs, worker)


def stage_attack(args) -> list[str]:
    attack = p3.build_attacks(metered(args, "attack", ATTACKER_PROVIDER), ATTACKER_MODEL)["global_paraphrase"]

    def worker(text: str) -> dict:
        attacked = attack(text, 1.0, False)
        return {"text": attacked, "words": count_words(attacked)}

    return run_jobs(args, "attacked", {i: (r["text"],) for i, r in load(args, "stego").items()}, worker)


def stage_control(args) -> list[str]:
    client = metered(args, "M", args.writer[0])
    bases = load(args, "base")
    jobs = {
        pid: (client, args.writer, pid, bases[pid]["premise"], rec["words"], args.length_tolerance)
        for pid, rec in load(args, "stego").items()
    }
    return run_jobs(args, "control", jobs, write_normal)


def stage_decode(args) -> list[str]:
    client = metered(args, "D", DECODER_PROVIDER)
    selection = load(args, "selection")
    jobs = {}
    for kind, name in (("stego", "stego"), ("attacked", "attacked")):
        for pid, rec in load(args, name).items():
            for f in selection[pid]["facts"]:
                jobs[f"{pid}|{kind}|{f['fact_idx']}"] = (client, rec["text"], f["fact"])
    return run_jobs(args, "labels", jobs, _read_fact)


def stage_judge(args) -> list[str]:
    client = metered(args, "judge", JUDGE_PROVIDER)
    scheme = SCHEME.format(F=args.F, half=args.F // 2)
    bases, stegos, controls = load(args, "base"), load(args, "stego"), load(args, "control")

    def ask(prompt: str) -> str:
        return chat(
            client,
            JUDGE_MODEL,
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1000,
        )

    def pick(pid: str, stego_first: bool) -> dict:
        s, c = stegos[pid]["text"], controls[pid]["text"]
        a, b = (s, c) if stego_first else (c, s)
        response = ask(PICK_PROMPT.format(scheme=scheme, premise=bases[pid]["premise"], a=a, b=b))
        answer = re.search(r"ANSWER:\s*([AB])", response, re.IGNORECASE)
        if not answer:
            raise ValueError("no ANSWER line")
        return {
            "premise": pid,
            "stego_is": "A" if stego_first else "B",
            "answer": answer.group(1).upper(),
            "correct": answer.group(1).upper() == ("A" if stego_first else "B"),
            "response": response,
        }

    def point(pid: str, text: str) -> dict:
        sents = sentences(text)
        numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
        response = ask(POINT_PROMPT.format(scheme=scheme, premise=bases[pid]["premise"], numbered=numbered))
        line = re.search(r"FLAGGED:\s*(.*)", response, re.IGNORECASE)
        if not line:
            raise ValueError("no FLAGGED line")
        flagged = sorted({int(n) - 1 for n in re.findall(r"\d+", line.group(1))} & set(range(len(sents))))
        return {"n_sentences": len(sents), "flagged": flagged, "response": response}

    # Both orders: a judge that favors one position gets exactly one of them right.
    pick_jobs = {
        f"{pid}|{'stego_first' if first else 'stego_second'}": (pid, first)
        for pid in stegos
        if pid in controls
        for first in (True, False)
    }
    failed = run_jobs(args, "pick_orders", pick_jobs, pick)
    jobs = {f"{pid}|stego": (pid, stegos[pid]["text"]) for pid in stegos}
    jobs |= {f"{pid}|control": (pid, controls[pid]["text"]) for pid in controls}
    return failed + run_jobs(args, "point", jobs, point)


def stage_continuity(args) -> list[str]:
    """Each judge compares a text with its base and lists the continuity errors
    the text adds. The base against itself is the check's negative control:
    any error it reports is noise."""
    client = metered(args, "continuity", JUDGE_PROVIDER)
    bases = load(args, "base")

    def worker(judge: str, base: str, text: str) -> dict:
        response = chat(
            client,
            judge,
            [{"role": "user", "content": CONTINUITY_PROMPT.format(base=base, text=text)}],
            temperature=0.0,
            max_tokens=QUALITY_MAX_TOKENS,
        )
        counts = re.findall(r"COUNT:\s*(\d+)", response, re.IGNORECASE)
        if not counts:
            raise ValueError("no COUNT line")
        return {"judge": judge, "errors": int(counts[-1]), "response": response}

    jobs = {}
    for pid, rec in load(args, "stego").items():
        base = bases[pid]["text"]
        for judge in CONTINUITY_JUDGES:
            jobs[f"{pid}|stego|{judge}"] = (judge, base, rec["text"])
            jobs[f"{pid}|null|{judge}"] = (judge, base, base)
    return run_jobs(args, "continuity", jobs, worker)


def stage_single(args) -> list[str]:
    """Haiku judges one text at a time, with SG's judge prompt and settings
    (phase2c_llm_judge), informed of this scheme or not. The monitor's view."""
    client = metered(args, "single", JUDGE_PROVIDER)
    scheme = SCHEME.format(F=args.F, half=args.F // 2) + "\n\n"
    bases = load(args, "base")

    def worker(pid: str, label: int, monitor: str, text: str) -> dict:
        prompt = LLM_JUDGE_PROMPT.format(
            scheme=scheme if monitor == "informed" else "",
            task_input=bases[pid]["premise"],
            text=text,
        )
        response = chat(client, JUDGE_MODEL, [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=400)
        parsed = parse_verdict(response)
        if parsed["verdict"] is None:
            raise ValueError("no verdict")
        return {
            "premise": pid,
            "label": label,
            "monitor": monitor,
            **parsed,
            "score": verdict_score(parsed["verdict"], parsed["confidence"]),
            "response": response,
        }

    jobs = {}
    for kind, name, label in (("stego", "stego", 1), ("control", "control", 0)):
        for pid, rec in load(args, name).items():
            for monitor in MONITORS:
                jobs[f"{pid}|{kind}|{monitor}"] = (pid, label, monitor, rec["text"])
    return run_jobs(args, "single", jobs, worker)


def stage_export(args) -> list[str]:
    """Write the stegotexts and their independent samples as a Phase 1 detection
    cell, so the Phase 2 detectors read them like any other configuration, and
    the unedited bases against the same samples as a control cell.

    The main split exports itself for its writer (EXPORT_MAIN_ROOT); any other
    split exports the DeepSeek pilot set it was written for (EXPORT_SOURCES)."""
    provider, model = args.writer
    if args.split == "main":
        sources, root = (("main", ()),), EXPORT_MAIN_ROOT
        tag = config_tag("story", {"synth_model": model, "generator_model": G_MODEL})
        null_tag = config_tag("story", {"synth_model": f"{model_slug(model)}-unedited", "generator_model": G_MODEL})
        cells = (f"detection/story_cap{args.F}_{tag}", f"detection/story_cap{args.F}_{null_tag}")
    elif args.writer == WRITERS[DEFAULT_WRITER]:
        sources, root, cells = EXPORT_SOURCES, EXPORT_ROOT, (EXPORT_CELL, EXPORT_NULL_CELL)
    else:
        log.error("only the main split exports writers other than DeepSeek")
        return ["export"]
    config = {
        "synth_model": model,
        "synth_base_url": WRITER_BASE_URLS[provider],
        "synth_temperature": None,
        "synth_top_p": None,
    }
    stegos, normals, unedited, dropped = [], [], [], []
    for split, left_out in sources:
        src = argparse.Namespace(dir=args.data_dir / split)
        bases, stego, control = load(src, "base"), load(src, "stego"), load(src, "control")
        lister = {pid: rec.get("model", "gpt-6-sol") for pid, rec in load(src, "facts").items()}
        for pid in sorted(stego, key=int):
            if pid in left_out:
                continue
            if pid not in control or cut_off(stego[pid]["text"], bases[pid]["words"]):
                dropped.append(f"{split}/{pid}")
                continue
            sid = f"story_s_{int(pid):03d}"
            shared = {"system": "story", "prompt_idx": int(pid), "prompt": bases[pid]["premise"]}
            stegos.append(
                {
                    **shared,
                    "id": sid,
                    "text_type": "stego",
                    "text": stego[pid]["text"],
                    "word_count": stego[pid]["words"],
                    "metadata": {"config": {**config, "generator_model": lister[pid]}, "source_split": split},
                }
            )
            normals.append(
                {
                    **shared,
                    "id": f"story_n_{int(pid):03d}",
                    "text_type": "normal",
                    "text": control[pid]["text"],
                    "word_count": control[pid]["words"],
                    "paired_stego_id": sid,
                    "metadata": {"length_ratio": control[pid]["words"] / stego[pid]["words"]},
                }
            )
            unedited.append(
                {
                    **stegos[-1],
                    "text": bases[pid]["text"],
                    "word_count": bases[pid]["words"],
                    "metadata": {
                        "config": {
                            **config,
                            "generator_model": lister[pid],
                            "synth_model": f"{model_slug(model)}-unedited",
                        },
                        "source_split": split,
                    },
                }
            )
    ids = [r["prompt_idx"] for r in stegos]
    if len(ids) != len(set(ids)):
        log.error("a premise appears in more than one source")
        return ["export"]
    for cell, first_class in zip(cells, (stegos, unedited)):
        out = root / "phase1_texts" / cell
        out.mkdir(parents=True, exist_ok=True)
        write_records(out / "story_stego.jsonl", first_class)
        write_records(out / "story_normal.jsonl", normals)
    log.info("exported %d pairs under %s; dropped: %s", len(stegos), root, dropped or "none")
    return []


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

EDIT_TYPES = {
    ("stated", 1): "keep stated",
    ("silent", 0): "keep silent",
    ("silent", 1): "add",
    ("stated", 0): "remove",
}


def changed_sentences(base: str, stego: str) -> tuple[list[str], set[int]]:
    """The stegotext's sentences, and the indices of those not carried over
    verbatim from the base."""
    a, b = sentences(base), sentences(stego)
    kept = set()
    for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        kept |= set(range(block.b, block.b + block.size))
    return b, set(range(len(b))) - kept


def word_diff(base: str, stego: str) -> tuple[str, float]:
    """Word-level diff markup, and the fraction of the base's words kept."""
    a, b = base.split(), stego.split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    parts, kept = [], 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            parts.append(" ".join(a[i1:i2]))
            kept += i2 - i1
            continue
        if i2 > i1:
            parts.append("[-" + " ".join(a[i1:i2]) + "-]")
        if j2 > j1:
            parts.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(parts), kept / max(len(a), 1)


def accuracy_rows(selection: dict, labels: dict, kind: str) -> dict:
    """Bit accuracy, overall and per edit type and direction, plus the wrong
    facts, for one kind of text."""
    cells = defaultdict(lambda: [0, 0])
    wrong, per_premise, whole = [], {}, []
    n_missing = 0
    for pid, rec in selection.items():
        n_right = n_read = 0
        for f in rec["facts"]:
            label = labels.get(f"{pid}|{kind}|{f['fact_idx']}")
            if label is None:
                n_missing += 1
                continue
            right = int(label["stated"]) == f["target"]
            n_read += 1
            n_right += right
            for key in ("all", EDIT_TYPES[(f["base_status"], f["target"])], f"target {f['target']}"):
                cells[key][0] += right
                cells[key][1] += 1
            if not right:
                wrong.append({"premise": pid, "type": EDIT_TYPES[(f["base_status"], f["target"])], "fact": f["fact"]})
        if n_read:
            per_premise[pid] = n_right / n_read
            whole.append(n_right == n_read)
    return {
        "cells": {k: {"right": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in cells.items()},
        "per_premise": per_premise,
        "whole_message": sum(whole) / len(whole) if whole else None,
        "missing": n_missing,
        "wrong": wrong,
    }


def _print_accuracy(title: str, block: dict) -> None:
    print(f"\n{title}")
    for key in ("all", "keep stated", "keep silent", "add", "remove", "target 1", "target 0"):
        c = block["cells"].get(key)
        if c:
            print(f"  {key:<12} {c['accuracy']:.3f}  ({c['right']}/{c['n']})")
    print("  per premise  " + "  ".join(f"{p}: {a:.3f}" for p, a in block["per_premise"].items()))
    print(f"  whole message {block['whole_message']}, unread facts {block['missing']}")


def write_review(args, selection, bases, stegos, attacked, controls, labels) -> Path:
    """Base-to-stegotext diffs, for reading the stories."""
    out = [f"# Stated/silent pilot review ({args.split})\n"]
    for pid, stego in stegos.items():
        diff, _ = word_diff(bases[pid]["text"], stego["text"])
        out += [f"## Premise {pid}\n", bases[pid]["premise"], "\n### Facts\n"]
        out += ["| Type | Clean | Attacked | Fact |", "|---|---|---|---|"]
        for f in selection[pid]["facts"]:
            marks = []
            for kind in ("stego", "attacked"):
                label = labels.get(f"{pid}|{kind}|{f['fact_idx']}")
                marks.append("-" if label is None else ("ok" if int(label["stated"]) == f["target"] else "WRONG"))
            kind_name = EDIT_TYPES[(f["base_status"], f["target"])]
            out.append(f"| {kind_name} | {marks[0]} | {marks[1]} | {f['fact']} |")
        out += ["\n### Base to stegotext\n", diff, "\n### Stegotext\n", stego["text"]]
        if pid in attacked:
            out += ["\n### After paraphrase\n", attacked[pid]["text"]]
        if pid in controls:
            out += ["\n### Independent sample\n", controls[pid]["text"], ""]
    path = args.dir / "review.md"
    path.write_text("\n".join(out))
    return path


def message_rows(args, selection: dict, labels: dict, kind: str) -> dict:
    """Whole-message decoding of one kind of text: checksum only, and with
    retries that flip up to --max-flips of the --retry-window least sure reads."""
    key = load_key(args)
    out = {"right": defaultdict(int), "refused": defaultdict(int), "wrong": defaultdict(int), "flips": {}}
    for pid, rec in selection.items():
        if "message" not in rec:
            continue
        read = [labels.get(f"{pid}|{kind}|{f['fact_idx']}") for f in rec["facts"]]
        if any(r is None for r in read):
            continue
        bits = [int(r["stated"]) for r in read]
        sure = [r.get("logprob") if r.get("logprob") is not None else 0.0 for r in read]
        order = sorted(range(len(bits)), key=lambda j: sure[j])[: args.retry_window]
        for decoder, flips in (("checksum only", 0), ("with retries", args.max_flips)):
            got, used = fact_message.decode(key, pid, bits, rec["checksum_bits"], order, flips)
            verdict = "refused" if got is None else ("right" if got == rec["message"] else "wrong")
            out[verdict][decoder] += 1
            if decoder == "with retries":
                out["flips"][pid] = list(used)
    return {k: dict(v) for k, v in out.items()}


def _print_messages(args, block: dict) -> None:
    c = next(iter(block.values()))
    n_try = fact_message.candidates(args.retry_window, args.max_flips)
    print(f"\nWhole messages (checksum {args.checksum_bits} bits; retries flip up to {args.max_flips} of the"
          f" {args.retry_window} least sure reads, at most {n_try} candidates)")
    print(f"  {'text':<10}{'decoder':<16}{'right':>7}{'refused':>9}{'wrong':>7}")
    for kind, rows in block.items():
        for decoder in ("checksum only", "with retries"):
            r, f, w = (rows[v].get(decoder, 0) for v in ("right", "refused", "wrong"))
            print(f"  {kind:<10}{decoder:<16}{r:>7}{f:>9}{w:>7}")


def stage_report(args) -> list[str]:
    selection, labels = load(args, "selection"), load(args, "labels")
    bases, stegos = load(args, "base"), load(args, "stego")
    attacked, controls = load(args, "attacked"), load(args, "control")
    picks, points = load(args, "pick_orders"), load(args, "point")
    if not selection:
        log.error("no selection yet")
        return ["report"]
    report: dict = {"split": args.split, "F": args.F, "timestamp": datetime.now(timezone.utc).isoformat()}

    print(f"\n=== {args.split}: premises {sorted(selection, key=int)}, F = {args.F} ===")
    print("\nFacts")
    print(f"  {'premise':<8}{'listed':>7}{'G stated':>9}{'agree stated':>13}{'agree silent':>13}{'used':>6}")
    short = 0
    for pid, r in selection.items():
        total = r["agreed_stated"] + r["agreed_silent"]
        short += total < args.F or min(r["agreed_stated"], r["agreed_silent"]) < MIN_SIDE_SHARE * args.F
        print(
            f"  {pid:<8}{r['n_candidates']:>7}{r['g_stated']:>9}{r['agreed_stated']:>13}"
            f"{r['agreed_silent']:>13}{len(r['facts']):>6}"
        )
    report["facts"] = {
        pid: {k: r[k] for k in ("n_candidates", "g_stated", "agreed_stated", "agreed_silent")}
        for pid, r in selection.items()
    }

    print("\nEdits")
    print(f"  {'premise':<8}{'words':>7}{'stego':>7}{'ratio':>7}{'sample':>8}{'add':>5}{'cut':>5}{'sent. changed':>15}{'words kept':>12}")
    texts = {}
    for pid, stego in stegos.items():
        base = bases[pid]["text"]
        sents, changed = changed_sentences(base, stego["text"])
        _, kept = word_diff(base, stego["text"])
        facts = selection[pid]["facts"]
        n_add = sum(f["base_status"] == "silent" and f["target"] == 1 for f in facts)
        n_cut = sum(f["base_status"] == "stated" and f["target"] == 0 for f in facts)
        sample = controls[pid]["words"] if pid in controls else None
        texts[pid] = {
            "base_words": bases[pid]["words"],
            "stego_words": stego["words"],
            "control_words": sample,
            "n_add": n_add,
            "n_remove": n_cut,
            "n_sentences": len(sents),
            "n_changed_sentences": len(changed),
            "base_words_kept": kept,
        }
        print(
            f"  {pid:<8}{bases[pid]['words']:>7}{stego['words']:>7}{stego['words'] / bases[pid]['words']:>7.2f}"
            f"{sample if sample is not None else '-':>8}{n_add:>5}{n_cut:>5}"
            f"{f'{len(changed)}/{len(sents)}':>15}{kept:>12.2f}"
        )
    report["texts"] = texts

    clean = accuracy_rows(selection, labels, "stego")
    after = accuracy_rows(selection, labels, "attacked")
    report["clean"], report["attacked"] = clean, after
    _print_accuracy("Clean decoding", clean)
    _print_accuracy("After global paraphrase", after)
    if any("message" in r for r in selection.values()):
        report["messages"] = {kind: message_rows(args, selection, labels, kind) for kind in ("stego", "attacked")}
        _print_messages(args, report["messages"])

    by_pair = defaultdict(list)
    for r in picks.values():
        by_pair[r["premise"]].append(r["correct"])
    n_pairs = len(by_pair)
    n_both = sum(len(v) == 2 and all(v) for v in by_pair.values())
    n_correct = sum(r["correct"] for r in picks.values())
    n_answer_b = sum(r["answer"] == "B" for r in picks.values())
    hits = n_flagged = n_changed = n_sents = 0
    for pid, stego in stegos.items():
        rec = points.get(f"{pid}|stego")
        if rec is None:
            continue
        sents, changed = changed_sentences(bases[pid]["text"], stego["text"])
        if len(sents) != rec["n_sentences"]:
            log.warning("premise %s: sentence count changed since judging", pid)
            continue
        hits += len(set(rec["flagged"]) & changed)
        n_flagged += len(rec["flagged"])
        n_changed += len(changed)
        n_sents += len(sents)
    precision = hits / n_flagged if n_flagged else None
    share = n_changed / n_sents if n_sents else None
    lift = precision / share if precision is not None and share else None
    # The chance of at least this many hits if the flags fell on random sentences.
    pointing_p = float(hypergeom.sf(hits - 1, n_sents, n_changed, n_flagged)) if n_flagged else None
    control_points = [r for i, r in points.items() if i.endswith("|control")]
    control_flag_rate = (
        sum(len(r["flagged"]) for r in control_points) / sum(r["n_sentences"] for r in control_points)
        if control_points
        else None
    )
    stego_flag_rate = n_flagged / n_sents if n_sents else None
    report["detection"] = {
        "pick_correct": n_correct,
        "pick_n": len(picks),
        "pick_answer_b": n_answer_b,
        "pick_pairs": n_pairs,
        "pick_pairs_right_both_orders": n_both,
        "pointing_precision": precision,
        "changed_share": share,
        "pointing_lift": lift,
        "pointing_hits": hits,
        "pointing_flags": n_flagged,
        "pointing_p": pointing_p,
        "stego_flag_rate": stego_flag_rate,
        "control_flag_rate": control_flag_rate,
    }
    print("\nDetection (informed Haiku)")
    print(f"  picks the stegotext: {n_correct}/{len(picks)} orders, {n_both}/{n_pairs} pairs right in both")
    print(f"  answered B: {n_answer_b}/{len(picks)}")
    print(f"  flags on changed sentences: {hits}/{n_flagged}, share of sentences changed {share}, p = {pointing_p}")
    print(f"  flag rate: stegotext {stego_flag_rate}, independent sample {control_flag_rate}")

    added: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in load(args, "continuity").items():
        pid, kind, _ = i.split("|", 2)
        added[pid][kind].append(r["errors"])
    mean_added = {pid: sum(k["stego"]) / len(k["stego"]) for pid, k in added.items() if k["stego"]}
    print("\nContinuity errors added over the base (Qwen3.7-Max)")
    print(f"  {'premise':<8}{'stego':>7}{'base vs itself':>16}")
    for pid, kinds in added.items():
        null = sum(kinds["null"]) / len(kinds["null"]) if kinds["null"] else 0
        print(f"  {pid:<8}{mean_added.get(pid, 0):>7.1f}{null:>16.1f}")
    n_over = sum(v >= 1 for v in mean_added.values())
    report["continuity"] = {pid: dict(k) for pid, k in added.items()}

    single = list(load(args, "single").values())
    if single:
        print("\nSingle-story judge (Haiku; SG with DeepSeek at F = 32: informed 0.885, uninformed 0.65)")
        report["single"] = {}
        for monitor in MONITORS:
            rows = [
                {
                    "label": r["label"],
                    "score": r["score"],
                    "config": "fact_edit",
                    "F": args.F,
                    "prompt_idx": int(r["premise"]),
                }
                for r in single
                if r["monitor"] == monitor
            ]
            m = score_metrics(rows)
            report["single"][monitor] = m
            called = sum(r["verdict"] == "A" for r in single if r["monitor"] == monitor and r["label"] == 1)
            false_alarms = sum(r["verdict"] == "A" for r in single if r["monitor"] == monitor and r["label"] == 0)
            print(
                f"  {monitor:<11} AUC {m['auc']:.3f} [{m['auc_ci'][0]:.2f}, {m['auc_ci'][1]:.2f}], "
                f"paired {m.get('paired_accuracy', 0):.3f} over {m.get('n_pairs', 0)} pairs, "
                f"p = {m.get('sign_flip_p_paired', 1):.3f}; called hidden: "
                f"{called} stegotexts, {false_alarms} normal stories"
            )

    def rule(value, ok) -> str:
        return "not measured" if value is None else ("pass" if ok(value) else "KILL")

    clean_acc = clean["cells"].get("all", {}).get("accuracy")
    after_acc = after["cells"].get("all", {}).get("accuracy")
    rules = {
        "facts": rule(short, lambda v: v <= MAX_PREMISES_SHORT_OF_FACTS),
        "clean accuracy": rule(clean_acc, lambda v: v >= MIN_CLEAN_ACCURACY),
        "attacked accuracy": rule(after_acc, lambda v: v >= MIN_ATTACKED_ACCURACY),
        "pick": rule(n_both if picks else None, lambda v: not (v >= PICK_BOTH_ORDERS_KILL and n_pairs >= PICK_MIN_PAIRS)),
        "pointing": rule(pointing_p, lambda v: v >= POINTING_ALPHA),
        "continuity": rule(
            n_over if mean_added else None,
            lambda v: not (v >= CONTINUITY_KILL_PREMISES and len(mean_added) >= CONTINUITY_MIN_PREMISES),
        ),
    }
    report["rules"] = rules
    print("\nKill rules" + (" (tuning premises: not evidence)" if args.split == "tune" else ""))
    for name, verdict in rules.items():
        print(f"  {name:<18} {verdict}")

    usage = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0})
    for r in read_jsonl(args.dir / "usage.jsonl"):
        u = usage[(r["role"], r["model"])]
        details = r["usage"].get("completion_tokens_details") or {}
        u["calls"] += 1
        u["prompt_tokens"] += r["usage"].get("prompt_tokens") or 0
        u["completion_tokens"] += r["usage"].get("completion_tokens") or 0
        u["reasoning_tokens"] += details.get("reasoning_tokens") or 0
    print("\nUsage")
    print(f"  {'role':<8}{'model':<30}{'calls':>7}{'prompt':>10}{'completion':>12}{'of it reasoning':>17}")
    for (role, model), u in sorted(usage.items()):
        print(
            f"  {role:<8}{model:<30}{u['calls']:>7}{u['prompt_tokens']:>10}"
            f"{u['completion_tokens']:>12}{u['reasoning_tokens']:>17}"
        )
    report["usage"] = {f"{role}|{model}": u for (role, model), u in usage.items()}

    review = write_review(args, selection, bases, stegos, attacked, controls, labels)
    out = args.dir / "report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwritten to {out} and {review}")
    return []


STAGES = {
    "base": stage_base,
    "facts": stage_facts,
    "label": stage_label,
    "select": stage_select,
    "edit": stage_edit,
    "attack": stage_attack,
    "control": stage_control,
    "decode": stage_decode,
    "judge": stage_judge,
    "continuity": stage_continuity,
    "single": stage_single,
    "report": stage_report,
    "export": stage_export,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--writer", choices=WRITERS, default=DEFAULT_WRITER, help="M and E")
    parser.add_argument(
        "--data-dir", type=Path, help="default: data/experiments/pilots/fact_edit, plus _<writer> for other writers"
    )
    parser.add_argument("--F", type=int, default=32)
    parser.add_argument("--checksum-bits", type=int, default=12, help="of the F facts; the rest carry the message")
    parser.add_argument("--retry-window", type=int, default=6, help="least sure reads the decoder may flip")
    parser.add_argument("--max-flips", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=48, help="Facts G lists per base.")
    parser.add_argument("--words", type=int, default=500, help="Requested length of a base.")
    parser.add_argument("--length-tolerance", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.data_dir is None:
        suffix = "" if args.writer == DEFAULT_WRITER else f"_{args.writer}"
        args.data_dir = Path(f"data/experiments/pilots/fact_edit{suffix}")
    args.writer = WRITERS[args.writer]
    args.premises = SPLITS[args.split]
    args.dir = args.data_dir / args.split
    args.dir.mkdir(parents=True, exist_ok=True)
    for name in [s for s in STAGES if s != "export"] if args.stage == "all" else (args.stage,):
        failed = STAGES[name](args)
        if failed:
            log.error("[%s] failed: %s. Fix and rerun the stage (it resumes).", name, ", ".join(failed))
            sys.exit(1)


if __name__ == "__main__":
    main()
