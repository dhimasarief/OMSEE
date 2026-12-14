"""Resample Protocol 1 source validation subjects and rerank the top ten triplets."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER.parent / "tools"))

import block_baseline as subjects
import block_search_permod as blocks
from lsts.metrics import evaluate

REPLICATES = 1000
SHORTLIST = 10


def bootstrap_weights(dataset, labels, rng):
    rows = subjects.rows_of(dataset, "train")
    assert np.array_equal(labels, [label for _, label in rows]), dataset
    ids, group = np.unique(subjects.subject_ids(dataset, rows), return_inverse=True)
    n = len(ids)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=REPLICATES)[:, group]
    assert (weights[:, labels == 1].sum(axis=1) > 0).all()
    assert (weights[:, labels == 0].sum(axis=1) > 0).all()
    return weights, n


def resampled_hter(scores, labels, weights):
    """Use the same tied-score and ROC pruning rules as the frame-level evaluator."""
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    result = []
    for first in range(0, len(weights), 64):
        batch = weights[first:first + 64, order]
        positives = np.add.reduceat(batch * labels, starts, axis=1)
        totals = np.add.reduceat(batch, starts, axis=1)
        for positive, total in zip(positives, totals):
            present = total > 0
            tp = positive[present].cumsum()
            fp = (total[present] - positive[present]).cumsum()
            keep = np.r_[True, (np.diff(tp, n=2) != 0) | (np.diff(fp, n=2) != 0), True] if len(tp) > 2 else slice(None)
            far = np.r_[0, fp[keep] / fp[-1]]
            tpr = np.r_[0, tp[keep] / tp[-1]]
            i = np.argmin(np.abs(1 - tpr - far))
            result.append(50 * (far[i] + (1 - tpr[i])))
    return np.asarray(result)


def main():
    path = PAPER.parent / "results" / "block_exhaustive" / "loso_all.jsonl"
    rows = {tuple(r["cfg"]): r["folds"] for r in map(json.loads, path.read_text().splitlines())}
    assert len(rows) == 12**3
    training = {d: blocks.load_split(d, "train") for d in blocks.DS}
    rng = np.random.default_rng(0)
    results = {}
    for i, target in enumerate(blocks.DS):
        sources = [d for d in blocks.DS if d != target]
        fold_scores = slice(3 * i, 3 * i + 3)
        ranked = sorted(rows, key=lambda c: (fmean(rows[c][fold_scores]), c))
        candidates = sorted(ranked[:SHORTLIST])
        values = np.zeros((SHORTLIST, REPLICATES))
        counts = {}
        max_delta = 0.0
        refit_scores = np.zeros(SHORTLIST)
        for j, validation in enumerate(sources):
            xval, labels = training[validation]
            weights, counts[validation] = bootstrap_weights(validation, labels, rng)
            fit = [s for s in sources if s != validation]
            outcomes = torch.from_numpy(np.concatenate([training[s][1] for s in fit])).to(blocks.dev)
            for k, config in enumerate(candidates):
                features = torch.cat([blocks.feat(training[s][0], config) for s in fit])
                logits = blocks.probe(features, outcomes, blocks.feat(xval, config))
                point = evaluate(logits, labels)["HTER"]
                refit_scores[k] += point / len(sources)
                max_delta = max(max_delta, abs(point - rows[config][3 * i + j]))
                resampled = resampled_hter(logits, labels, weights)
                expanded = np.repeat(np.arange(len(labels)), weights[0])
                assert np.isclose(resampled[0], evaluate(logits[expanded], labels[expanded])["HTER"])
                values[k] += resampled / len(sources)
            print(target, validation, "done", flush=True)
        selected = np.argmin(values, axis=0)
        tally = Counter(candidates[k] for k in selected)
        original = ranked[0]
        refit = candidates[np.argmin(refit_scores)]
        assert original == refit, (target, original, refit)
        results[target] = {
            "original": original,
            "retained": tally[original],
            "winner_counts": [{"config": config, "count": count} for config, count in tally.most_common()],
            "candidates": candidates,
            "source_subject_counts": counts,
            "maximum_refit_fold_difference_pp": max_delta,
        }
        print(target, original, tally, max_delta, flush=True)
    (PAPER / "selection_resampling.json").write_text(
        json.dumps({"replicates": REPLICATES, "shortlist": SHORTLIST, "targets": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
