"""Build the SG premise list for the detection track (ARR October revision).

The camera-ready pool (``story_prompts.json``) is 20 seed premises (ids 0-19)
plus 280 GPT-4.1 expansions that drift into one formula ("A Ghanaian cocoa
farmer finds ..."): from id ~60 on, most open with a nationality or a city.
The detection track already holds texts for ids 0-39, and recovery uses 0-31,
so those stay; ids 40+ are replaced by new premises in the seeds' style,
written by five model families the pipeline uses nowhere else (writers,
G, decoder, attacker, judges and detectors are GPT-6, DeepSeek, Qwen, Gemma,
GLM and Claude), so no single generator's habits set the input distribution.

Each (model, genre) call asks for a few premises with the seeds as style
anchors. Candidates are kept only if they

    * do not open with an article and a proper noun ("A Tokyo ...", "An
      Icelandic ..."), which none of the seeds does;
    * are 20-60 words (seeds: 26-44);
    * are not near-duplicates (TF-IDF cosine < --max-similarity) of any
      camera-ready premise or of an earlier kept one;

and punctuation is normalised to the seeds' (straight quotes, spaced dashes).
The kept premises are interleaved across models and genres, so the source model
is spread evenly over the ids and over any input that later fails to encode.

Writes, under data/experiments/prompts/:

    story_prompts_detection.json      ids 0-39 copied verbatim from
                                      story_prompts.json, then the new ones
                                      (with source_model and genre)
    story_prompts_detection_raw.jsonl every reply and every rejected candidate

TF-IDF on texts this short stays below ~0.25 even for the same concept, so the
similarity filter catches only near-verbatim copies. Duplicate concepts found
on reading are swapped afterwards with ``--swap ID:DUPLICATE_OF ...``: each
listed premise is replaced by the first unused candidate of the same model and
genre from the raw log (no API call), and the swap is recorded under
``construction.swaps``.

Usage:
    python -m experiments.utils.detection_premises --dry-run
    python -m experiments.utils.detection_premises
    python -m experiments.utils.detection_premises --swap 46:45 54:53
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from experiments.utils.api import chat
from experiments.utils.io import append_jsonl
from experiments.utils.system_factory import make_openrouter_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PROMPTS_DIR = Path("data/experiments/prompts")
SOURCE = "story_prompts.json"
OUT = "story_prompts_detection.json"
RAW = "story_prompts_detection_raw.jsonl"

N_KEEP_FROM_SOURCE = 40  # ids 0-39 already have detection texts
N_SEEDS = 20  # the hand-picked premises, used as style anchors
N_NEW = 80  # ids 40-119: 70 needed for 110 detection inputs, plus spares
PER_CALL = 6  # premises asked per (model, genre) call; filtering drops some

# Five families outside the pipeline, on OpenRouter.
MODELS = (
    "mistralai/mistral-medium-3-5",
    "meta-llama/llama-4-maverick",
    "x-ai/grok-4.7",
    "minimax/minimax-m3",
    "moonshotai/kimi-k2.6",
)

# The seeds' genres, each with a seed example of it.
GENRES = {
    "realist drama": "family, work or relationships, with no supernatural or "
    "technological twist (like the estranged siblings and the food critic)",
    "crime or political thriller": "a hidden crime, conspiracy or moral "
    "dilemma (like the retired detective, the forger and the war correspondent)",
    "near-future science fiction": "a plausible technology with a human cost "
    "(like the memory backups, the space-station botanist and the AI chatbot)",
    "uncanny mystery": "one impossible element in an ordinary life (like the "
    "self-playing guitar, the student's predictions and the postal worker's letters)",
    "historical or archaeological mystery": "a discovery about the past that "
    "reaches into the present (like the monastery manuscript)",
}

PROMPT = """Here are story premises written for a fiction-writing corpus:

{seeds}

Write {n} NEW premises in the same style, all in this genre: {genre}, meaning {genre_desc}.

Each premise must:
- be one or two sentences, 25-45 words;
- name the protagonist by role or situation ("a night-shift nurse", "two estranged siblings"), never by a personal name, nationality or city;
- not start with "A" or "An" followed by a place, nationality or proper noun;
- set up a concrete situation and end on a conflict, decision or revelation;
- differ from the examples and from each other in protagonist, setting and premise.

Return only JSON: {{"premises": ["...", "..."]}}"""

PROPER_OPENER = re.compile(r"^(?:An?|The)\s+[A-Z]")


def normalise(p: str) -> str:
    """The seeds' punctuation: straight quotes, spaced em dashes."""
    p = p.strip().strip('"').strip()
    p = p.replace("’", "'").replace("‘", "'")
    p = p.replace("“", '"').replace("”", '"')
    p = re.sub(r"\s*—\s*", " — ", p)
    return re.sub(r"\s+", " ", p)


def parse_premises(reply: str) -> list[str]:
    """The ``premises`` list of the last JSON object in a reply."""
    for match in reversed(list(re.finditer(r"\{.*\}", reply, re.DOTALL))):
        try:
            got = json.loads(match.group(0)).get("premises", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        return [p for p in got if isinstance(p, str)]
    raise ValueError(f"no premises JSON in reply: {reply[:200]!r}")


def build_prompt(seeds: list[str], genre: str, n: int) -> str:
    return PROMPT.format(
        seeds="\n".join(f"- {s}" for s in seeds),
        n=n,
        genre=genre,
        genre_desc=GENRES[genre],
    )


def ask(client, model: str, genre: str, seeds: list[str], raw_path: Path) -> list[dict]:
    reply = chat(
        client,
        model,
        [{"role": "user", "content": build_prompt(seeds, genre, PER_CALL)}],
        temperature=1.0,
        max_tokens=6000,
    )
    append_jsonl(raw_path, {"kind": "reply", "model": model, "genre": genre, "reply": reply})
    return [{"premise": normalise(p), "model": model, "genre": genre} for p in parse_premises(reply)]


def reject_reason(p: str) -> str | None:
    if PROPER_OPENER.match(p):
        return "proper-noun opener"
    n = len(p.split())
    if not 20 <= n <= 60:
        return f"{n} words"
    return None


def interleave(groups: list[list[dict]]) -> list[dict]:
    return [x for row in zip_longest(*groups) for x in row if x is not None]


def swap(pairs: list[str]) -> None:
    """Replace duplicate premises in the written file with unused candidates of
    the same model and genre from the raw log, in log order."""
    path, raw_path = PROMPTS_DIR / OUT, PROMPTS_DIR / RAW
    data = json.loads(path.read_text())
    prompts = data["prompts"]
    used = {p["premise"] for p in prompts}
    unused = [
        r for r in map(json.loads, raw_path.read_text().splitlines())
        if r["kind"] == "rejected" and r["reason"] == "model quota full"
    ]  # fmt: skip
    swaps = data["construction"].setdefault("swaps", [])
    for pair in pairs:
        pid, dup_of = (int(x) for x in pair.split(":"))
        old = prompts[pid]
        if pid < N_KEEP_FROM_SOURCE:
            raise SystemExit(f"id {pid} is a camera-ready premise; only new ones are swapped")
        new = next(
            (r for r in unused
             if r["model"] == old["source_model"] and r["genre"] == old["genre"]
             and r["premise"] not in used),
            None,
        )  # fmt: skip
        if new is None:
            raise SystemExit(f"no unused {old['source_model']} / {old['genre']} candidate for id {pid}")
        used.add(new["premise"])
        prompts[pid] = {**old, "premise": new["premise"]}
        swaps.append({"id": pid, "duplicate_of": dup_of, "old": old["premise"], "new": new["premise"]})
        log.info("id %d (duplicate of %d) -> %s", pid, dup_of, new["premise"])
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    log.info("wrote %s", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-similarity", type=float, default=0.45,
                    help="TF-IDF cosine above which a candidate is a near-duplicate.")
    ap.add_argument("--dry-run", action="store_true", help="Print one prompt; no calls.")
    ap.add_argument("--swap", nargs="+", metavar="ID:DUPLICATE_OF",
                    help="Swap duplicate premises in the written file (no API calls).")
    args = ap.parse_args()  # fmt: skip
    if args.swap:
        swap(args.swap)
        return

    source = json.loads((PROMPTS_DIR / SOURCE).read_text())["prompts"]
    seeds = [p["premise"] for p in source[:N_SEEDS]]
    if args.dry_run:
        print(build_prompt(seeds, next(iter(GENRES)), PER_CALL))
        log.info("%d calls (%d models x %d genres), %d premises each",
                 len(MODELS) * len(GENRES), len(MODELS), len(GENRES), PER_CALL)  # fmt: skip
        return

    raw_path = PROMPTS_DIR / RAW
    client = make_openrouter_client()
    jobs = [(m, g) for m in MODELS for g in GENRES]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        replies = dict(zip(jobs, pool.map(lambda j: ask(client, *j, seeds, raw_path), jobs)))

    # Per model, genres interleaved; then models interleaved.
    candidates = interleave(
        [interleave([replies[(m, g)] for g in GENRES]) for m in MODELS]
    )

    reference = [p["premise"] for p in source]
    vectorizer = TfidfVectorizer(stop_words="english").fit(
        reference + [c["premise"] for c in candidates]
    )
    kept: list[dict] = []
    per_model = {m: 0 for m in MODELS}
    for c in candidates:
        reason = reject_reason(c["premise"])
        if reason is None:
            sims = cosine_similarity(
                vectorizer.transform([c["premise"]]),
                vectorizer.transform(reference + [k["premise"] for k in kept]),
            )
            if sims.max() >= args.max_similarity:
                reason = f"similarity {sims.max():.2f}"
        if reason is None and per_model[c["model"]] >= N_NEW // len(MODELS):
            reason = "model quota full"
        if reason is not None:
            append_jsonl(raw_path, {"kind": "rejected", "reason": reason, **c})
            continue
        per_model[c["model"]] += 1
        kept.append(c)

    log.info("kept %d of %d candidates; per model: %s", len(kept), len(candidates), per_model)
    if len(kept) < N_NEW:
        raise SystemExit(f"only {len(kept)} premises kept, need {N_NEW}: rerun or loosen filters")

    prompts = [dict(p, source=SOURCE) for p in source[:N_KEEP_FROM_SOURCE]]
    for i, c in enumerate(kept, start=N_KEEP_FROM_SOURCE):
        prompts.append({"id": i, "premise": c["premise"], "source_model": c["model"], "genre": c["genre"]})
    out = {
        "prompts": prompts,
        "construction": {
            "kept_from": SOURCE,
            "kept_ids": [0, N_KEEP_FROM_SOURCE - 1],
            "new_ids": [N_KEEP_FROM_SOURCE, len(prompts) - 1],
            "models": list(MODELS),
            "genres": list(GENRES),
            "per_call": PER_CALL,
            "temperature": 1.0,
            "style_anchors": f"{SOURCE} ids 0-{N_SEEDS - 1}",
            "filters": {
                "proper_noun_opener": PROPER_OPENER.pattern,
                "words": [20, 60],
                "max_tfidf_cosine": args.max_similarity,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    }
    path = PROMPTS_DIR / OUT
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log.info("wrote %d premises to %s", len(prompts), path)


if __name__ == "__main__":
    main()
