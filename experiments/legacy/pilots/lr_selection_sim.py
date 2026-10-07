"""Pilot simulation: can the encoder pick citations the way a normal writer
does, without touching the decoder?

The decoder only sorts the cited references by keyrank and reads their bits, so
it never needs to know which references the encoder passed over. The encoder
may therefore skip any reference it likes during the keyrank walk. This
simulates skip rules on the detection set's papers, against that set's normal
texts, with the monitors of lr_selection_test (citation selection only; the
prose is not simulated):

- keyed: the current walk (every reference eligible), resimulated as a check;
- top-K: only the fraction ``frac`` of the bibliography most relevant to the
  paper is eligible, ranked by TF-IDF (a ranker the monitor does not use) or by
  the monitor's own embedding;
- weighted: each reference is eligible with probability q / max q, q a model
  of "cited by a normal writer" fit on the other papers' normal texts, on
  TF-IDF relevance + year only, or on all of the monitor's features.

Keys, bits and messages are drawn at random per pair; a walk that runs out of
references fails (reported: the capacity cost of skipping).

Usage:
    python -m experiments.pilots.lr_selection_sim
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.pilots.lr_selection_test import (
    FEATURES,
    OUT,
    SOURCES,
    cited,
    evaluate,
    load_pairs,
    paper_features,
)
from experiments.utils.stegoanalysis_common import _litreview_corpus
from systems.core.litreview import prepare_references

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SEED = 7
TFIDF, YEAR = FEATURES.index("rel_tfidf"), FEATURES.index("year")


def walk(n: int, n_bits: int, eligible: np.ndarray, rng) -> set[int] | None:
    """The keyrank walk over ``n`` references with a random key and message,
    skipping ineligible ones."""
    order = rng.permutation(n)
    bits = rng.integers(0, 2, n)
    out, i = set(), 0
    for b in rng.integers(0, 2, n_bits):
        while i < n and not (eligible[order[i]] and bits[order[i]] == b):
            i += 1
        if i == n:
            return None
        out.add(int(order[i]))
        i += 1
    return out


def q_models(pairs, feats, cols) -> dict[int, np.ndarray]:
    """Per paper, P(cited by a normal writer) from a model fit on the other papers."""
    papers = sorted({p["corpus_idx"] for p in pairs})
    out = {}
    for held in papers:
        X, y = [], []
        for p in pairs:
            if p["corpus_idx"] == held:
                continue
            f = feats[p["corpus_idx"]]
            lab = np.zeros(len(f))
            lab[sorted(p["normal_set"])] = 1
            X.append(f[:, cols])
            y.append(lab)
        clf = LogisticRegression(max_iter=2000).fit(np.vstack(X), np.concatenate(y))
        out[held] = clf.predict_proba(feats[held][:, cols])[:, 1]
    return out


def main() -> None:
    from sentence_transformers import SentenceTransformer

    corpus = _litreview_corpus()
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    pairs = load_pairs(SOURCES["detection (old pipeline)"], corpus)
    feats = {}
    for p in pairs:
        paper = corpus[p["corpus_idx"]]
        refs = prepare_references(paper["references"])
        index = {(r["author_last_name"].lower(), int(r["year"])): i for i, r in enumerate(refs)}
        p["normal_set"], _ = cited(p["normal"], index)
        if p["corpus_idx"] not in feats:
            feats[p["corpus_idx"]] = paper_features(paper, refs, model)
    pairs = [p for p in pairs if len(p["normal_set"]) >= 2]
    q = {
        "tfidf+year": q_models(pairs, feats, [TFIDF, YEAR]),
        "all features": q_models(pairs, feats, list(range(len(FEATURES)))),
    }

    def rule(name: str, arg):
        def eligible(p, rng):
            f = feats[p["corpus_idx"]]
            if name == "keyed":
                return np.ones(len(f), bool)
            if name.startswith("top-K"):
                col = TFIDF if "tfidf" in name else FEATURES.index("rel_emb")
                return f[:, col] >= 1 - arg
            w = q[arg][p["corpus_idx"]]
            return rng.random(len(f)) < w / w.max()
        return eligible

    rules = {"keyed": rule("keyed", None)}
    for frac in (0.3, 0.5, 0.7):
        rules[f"top-K tfidf frac={frac}"] = rule("top-K tfidf", frac)
        rules[f"top-K embedding frac={frac}"] = rule("top-K emb", frac)
    for m in q:
        rules[f"weighted ({m})"] = rule("weighted", m)

    summary = {}
    for name, eligible in rules.items():
        rng = np.random.default_rng(SEED)
        sim, failed = [], 0
        for p in pairs:
            s = walk(len(feats[p["corpus_idx"]]), p["F"], eligible(p, rng), rng)
            if s is None:
                failed += 1
                continue
            sim.append(p | {"stego_set": s})
        by_f = {}
        for f in sorted({p["F"] for p in pairs}):
            ps = [p for p in sim if p["F"] == f]
            n_f = sum(p["F"] == f for p in pairs)
            cell = evaluate(ps, feats) if len(ps) > 10 else {}
            cell["walk_failed"] = round(1 - len(ps) / n_f, 3)
            cell["rel_pct stego/normal"] = [
                round(float(np.mean([feats[p["corpus_idx"]][sorted(p[k]), 0].mean() for p in ps])), 3)
                for k in ("stego_set", "normal_set")
            ]
            by_f[f"F={f}"] = cell
        summary[name] = by_f
        log.info("%s: %d/%d walks failed; %s", name, failed, len(pairs),
                 {k: (v.get("per_reference_adaptive", {}).get("acc"), v.get("set_model", {}).get("acc"), v["walk_failed"]) for k, v in by_f.items()})
    with open(OUT / "simulation.json", "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
