"""Evaluate Protocol 1 controls using OFCLIP and cached folds/features."""

import itertools
import json
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

PAPER = Path(__file__).resolve().parent
EXPERIMENTS = PAPER.parent
sys.path.insert(0, str(EXPERIMENTS / "tools"))

import block_search_permod as blocks
from lsts.metrics import evaluate


def selections(rows, index):
    def score(config):
        return fmean(rows[config][3 * index : 3 * index + 3]), config

    full = min(rows, key=score)
    cap = sum(full)
    shared = min(((b,) * 3 for b in range(1, cap // 3 + 1)), key=score)
    tied = min((c for c in rows if c[1] == c[2] and sum(c) <= cap), key=score)
    coarse = set(itertools.product((1, 4, 7, 10, 12), repeat=3))
    anchor = min(coarse, key=score)
    neighbors = set(itertools.product(*(range(max(1, b - 1), min(12, b + 1) + 1) for b in anchor)))
    staged = coarse | neighbors
    return {"full": full, "shared": shared, "tied": tied, "staged": min(staged, key=score)}, len(staged)


def main():
    grid = EXPERIMENTS / "results" / "block_exhaustive" / "loso_all.jsonl"
    records = [json.loads(line) for line in grid.read_text(encoding="utf-8").splitlines()]
    rows = {tuple(row["cfg"]): row["folds"] for row in records}
    assert len(records) == len(rows) == 12**3
    assert all(len(scores) == 12 for scores in rows.values())
    print(torch.__version__, blocks.dev, flush=True)
    train = {d: blocks.load_split(d, "train") for d in blocks.DS}
    results = {}
    for i, target in enumerate(blocks.DS):
        configs, count = selections(rows, i)
        print(target, configs, count, flush=True)
        features, labels = blocks.load_split(target, "test")
        sources = [d for d in blocks.DS if d != target]
        ytr = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(blocks.dev)
        results[target] = {"staged_candidates": count, "readouts": {}}
        for name, config in configs.items():
            xtr = torch.cat([blocks.feat(train[d][0], config) for d in sources])
            scores = blocks.probe(xtr, ytr, blocks.feat(features, config))
            metrics = evaluate(scores, labels)
            results[target]["readouts"][name] = {
                "blocks": config,
                "source_HTER": fmean(rows[config][3 * i : 3 * i + 3]),
                "HTER": metrics["HTER"],
                "AUC": metrics["AUC"],
            }
            print(name, metrics["HTER"], metrics["AUC"], flush=True)
    (PAPER / "compute_controls.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
