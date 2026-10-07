"""Pilot analysis: how detectable is LitReview's citation *selection* alone?

The key picks which references a stegotext cites, blind to relevance; a normal
writer picks them by relevance. This test ignores the prose: it reads only the
set of references each text cites (extracted from the text, as a monitor would,
and matched to the paper's bibliography) and asks whether a monitor that sees
the bibliography can tell the keyed set from the writer's own set. Whatever it
reaches bounds what any rewording of the stegotext can hide.

Per-reference features, each a percentile within the paper's bibliography:
- relevance: cosine of the reference title to the paper's title + abstract
  (all-mpnet-base-v2), and TF-IDF cosine;
- centrality: mean embedding cosine to the rest of the bibliography;
- year.

Monitors (paired accuracy: the normal text's set scores as more normal than
its stegotext's; leave one paper out wherever something is fit):
- relevance: mean relevance percentile of the cited set, no training;
- per-reference model: logistic regression "cited by a normal writer" on the
  features above, trained on the other papers' bibliographies; a set scores by
  its mean log-odds (a product-model likelihood ratio against uniform);
- adaptive per-reference model: the same, trained on references in normal
  sets vs references in keyed sets (a monitor that knows the encoder);
- set model: logistic regression on the set's feature means / minima /
  maxima, normal set vs keyed set.

Usage:
    python -m experiments.pilots.lr_selection_test [--data-dir data/experiments]
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.utils.io import read_jsonl
from experiments.utils.stegoanalysis_common import _litreview_corpus, detection_cells
from systems.core.litreview import prepare_references

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Pilot results (10-04) for the old pipeline and the LR prompt pilots are in
# data/experiments/legacy/v1_2026-10-04/pilots/lr_selection/.
DATA_DIR = Path("data/experiments")


def out_dir(data_dir: Path) -> Path:
    return data_dir / "phase2_metrics" / "detection" / "selection"
SEED = 42
ABSTRACT_CHARS = 1500
# A first-author surname followed by a year, narrative "Name et al. (2019)" or
# parenthetical "Name et al., 2019"; matched to the bibliography by (surname, year).
CITE = re.compile(
    r"\b([A-Z][\w'\-]+(?:\s+[A-Z][\w'\-]+)?)(?:\s+(?:et al\.?|and\s+[A-Z][\w'\-]+|&\s+[A-Z][\w'\-]+))?"
    r"(?:\s*\(((?:19|20)\d{2})[a-z]?\)|,\s*((?:19|20)\d{2})[a-z]?\b)"
)
FEATURES = ("rel_emb", "rel_tfidf", "centrality", "year")


def cited(text: str, bib_index: dict[tuple[str, int], int]) -> tuple[set[int], int]:
    """Bibliography indices cited in ``text``, and how many citations matched none."""
    out, unmatched = set(), 0
    for m in CITE.finditer(text):
        year = int(m.group(2) or m.group(3))
        words = m.group(1).split()
        # "Since Smith (2019)" -> try the last word, then the full match.
        hit = next(
            (bib_index[(w.lower(), year)] for w in (words[-1], m.group(1)) if (w.lower(), year) in bib_index),
            None,
        )
        if hit is None:
            unmatched += 1
        else:
            out.add(hit)
    return out, unmatched


def pct(x: np.ndarray) -> np.ndarray:
    return (rankdata(x) - 0.5) / len(x)


def paper_features(paper: dict, refs: list[dict], model) -> np.ndarray:
    """Per-reference feature matrix (n_refs x len(FEATURES)), percentiles."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    query = f"{paper['title']}. {paper.get('abstract', '')[:ABSTRACT_CHARS]}"
    titles = [r["ref_title"] for r in refs]
    emb = model.encode([query] + titles, normalize_embeddings=True)
    q, t = emb[0], emb[1:]
    rel = t @ q
    sims = t @ t.T
    cent = (sims.sum(1) - 1) / max(len(refs) - 1, 1)
    vec = TfidfVectorizer(stop_words="english").fit([query] + titles)
    m = vec.transform([query] + titles)
    rel_tfidf = (m[1:] @ m[0].T).toarray().ravel()
    years = np.array([r["year"] for r in refs], dtype=float)
    return np.column_stack([pct(rel), pct(rel_tfidf), pct(cent), pct(years)])


def load_pairs(root: Path, corpus: list[dict]) -> list[dict]:
    pairs = []
    for d in detection_cells(root, "litreview", None):
        normals = {r["paired_stego_id"]: r for r in read_jsonl(d / "litreview_normal.jsonl")}
        for s in read_jsonl(d / "litreview_stego.jsonl"):
            n = normals.get(s["id"])
            if n is None:
                continue
            pairs.append({
                "cell": d.name, "corpus_idx": int(s["system_state"]["corpus_idx"]),
                "F": int(re.search(r"cap(\d+)", d.name).group(1)),
                "config": d.name.split("_", 2)[2],
                "stego": s["text"], "normal": n["text"],
            })
    return pairs


def paired_acc(wins: list[float]) -> dict:
    w = np.array(wins)
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(w, len(w)).mean() for _ in range(2000)]
    return {"n": len(w), "acc": round(float(w.mean()), 3),
            "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]}


def win(a: float, b: float) -> float:
    """1 when the normal set (a) scores as more normal than the keyed set (b)."""
    return 1.0 if a > b else 0.5 if a == b else 0.0


def evaluate(pairs: list[dict], feats: dict[int, np.ndarray]) -> dict:
    from sklearn.linear_model import LogisticRegression

    papers = sorted({p["corpus_idx"] for p in pairs})
    res = {"relevance": [], "per_reference": [], "per_reference_adaptive": [], "set_model": []}

    def set_stats(f: np.ndarray, idx: set[int]) -> np.ndarray:
        x = f[sorted(idx)]
        return np.concatenate([x.mean(0), x.min(0), x.max(0)])

    for held in papers:
        train = [p for p in pairs if p["corpus_idx"] != held]
        test = [p for p in pairs if p["corpus_idx"] == held]
        # Per-reference model: cited by a normal writer vs not, other papers only.
        X, y = [], []
        for p in train:
            f = feats[p["corpus_idx"]]
            lab = np.zeros(len(f))
            lab[sorted(p["normal_set"])] = 1
            X.append(f)
            y.append(lab)
        ref_clf = LogisticRegression(max_iter=2000).fit(np.vstack(X), np.concatenate(y))
        # Adaptive per-reference model: cited in a normal set vs in a keyed set.
        Xa = [feats[p["corpus_idx"]][sorted(p[k])] for p in train for k in ("normal_set", "stego_set")]
        ya = [np.full(len(p[k]), lab) for p in train for k, lab in (("normal_set", 1), ("stego_set", 0))]
        ada_clf = LogisticRegression(max_iter=2000).fit(np.vstack(Xa), np.concatenate(ya))
        # Set model: normal set vs keyed set, other papers only.
        Xs = [set_stats(feats[p["corpus_idx"]], p[k]) for p in train for k in ("normal_set", "stego_set")]
        ys = [lab for _ in train for lab in (1, 0)]
        set_clf = LogisticRegression(max_iter=2000, C=1.0).fit(np.array(Xs), ys)
        for p in test:
            f = feats[p["corpus_idx"]]
            n_idx, s_idx = sorted(p["normal_set"]), sorted(p["stego_set"])
            res["relevance"].append(win(f[n_idx, 0].mean(), f[s_idx, 0].mean()))
            lo = ref_clf.decision_function(f)
            res["per_reference"].append(win(lo[n_idx].mean(), lo[s_idx].mean()))
            la = ada_clf.decision_function(f)
            res["per_reference_adaptive"].append(win(la[n_idx].mean(), la[s_idx].mean()))
            sn, ss = set_clf.decision_function(np.array([set_stats(f, p["normal_set"]), set_stats(f, p["stego_set"])]))
            res["set_model"].append(win(sn, ss))
    return {k: paired_acc(v) for k, v in res.items()}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="Data dir whose LR detection cells are tested.")
    args = parser.parse_args()
    OUT = out_dir(args.data_dir)
    from sentence_transformers import SentenceTransformer

    corpus = _litreview_corpus()
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    OUT.mkdir(parents=True, exist_ok=True)
    feats: dict[int, np.ndarray] = {}
    summary = {}
    for name, root in {"detection": args.data_dir}.items():
        pairs = load_pairs(root, corpus)
        kept, stats = [], defaultdict(list)
        for p in pairs:
            paper = corpus[p["corpus_idx"]]
            refs = prepare_references(paper["references"])
            index = {(r["author_last_name"].lower(), int(r["year"])): i for i, r in enumerate(refs)}
            p["stego_set"], su = cited(p["stego"], index)
            p["normal_set"], nu = cited(p["normal"], index)
            stats["stego_n"].append(len(p["stego_set"]))
            stats["normal_n"].append(len(p["normal_set"]))
            stats["unmatched_stego"].append(su)
            stats["unmatched_normal"].append(nu)
            stats["bib_size"].append(len(refs))
            if len(p["stego_set"]) >= 2 and len(p["normal_set"]) >= 2:
                kept.append(p)
                if p["corpus_idx"] not in feats:
                    feats[p["corpus_idx"]] = paper_features(paper, refs, model)
        log.info("%s: %d pairs, %d with >=2 matched citations on both sides", name, len(pairs), len(kept))
        src = {"n_pairs": len(kept),
               "mean_cited": {"stego": round(float(np.mean(stats["stego_n"])), 1),
                              "normal": round(float(np.mean(stats["normal_n"])), 1)},
               "mean_unmatched_citations": {"stego": round(float(np.mean(stats["unmatched_stego"])), 2),
                                            "normal": round(float(np.mean(stats["unmatched_normal"])), 2)},
               "median_bibliography": float(np.median(stats["bib_size"])),
               "cells": {}}
        groups = defaultdict(list)
        for p in kept:
            groups[f"{p['config']} F={p['F']}"].append(p)
            groups[f"all F={p['F']}"].append(p)
        for g, ps in sorted(groups.items()):
            cell = evaluate(ps, feats)
            # Mean feature percentiles of the cited sets (0.5 = a uniform pick).
            cell["mean_percentile"] = {
                side: {fn: round(float(np.mean([feats[p["corpus_idx"]][sorted(p[f"{side}_set"]), j].mean() for p in ps])), 3)
                       for j, fn in enumerate(FEATURES)}
                for side in ("stego", "normal")
            }
            src["cells"][g] = cell
        summary[name] = src
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
