"""Compare three block-allocation families under common source-only budgets."""

import json
from statistics import fmean

import numpy as np
import torch

from modality_robustness import B, DS, EXPERIMENTS, PAPER, evaluate

BUDGETS = (9, 11, 15)
FAMILIES = {
    "shared": lambda c: c[0] == c[1] == c[2],
    "tied": lambda c: c[1] == c[2],
    "tied_rgb_depth": lambda c: c[0] == c[1],
    "tied_rgb_ir": lambda c: c[0] == c[2],
    "unrestricted": lambda c: True,
}


def main():
    grid = EXPERIMENTS / "results" / "block_exhaustive" / "loso_all.jsonl"
    rows = {tuple(r["cfg"]): r["folds"] for r in map(json.loads, grid.read_text().splitlines())}
    assert len(rows) == 12**3 and all(len(x) == 12 for x in rows.values())
    train = {d: B.load_split(d, "train") for d in DS}
    report = {cap: {} for cap in BUDGETS}
    for i, target in enumerate(DS):
        sources = [s for s in DS if s != target]
        yfit = torch.from_numpy(np.concatenate([train[s][1] for s in sources])).to(B.dev)
        xtest, ytest = B.load_split(target, "test")
        scores = {}
        for cap in BUDGETS:
            report[cap][target] = {}
            for name, valid in FAMILIES.items():
                candidates = [c for c in rows if sum(c) <= cap and valid(c)]
                source_error, c = min((fmean(rows[c][3*i:3*i+3]), c) for c in candidates)
                if c not in scores:
                    xfit = torch.cat([B.feat(train[s][0], c) for s in sources])
                    scores[c] = evaluate(B.probe(xfit, yfit, B.feat(xtest, c)), ytest)
                report[cap][target][name] = {
                    "blocks": c, "candidates": len(candidates), "source_HTER": source_error,
                    "HTER": scores[c]["HTER"], "AUC": scores[c]["AUC"],
                    "GFLOPs": 0.693633024 + 2.90790912 * sum(c),
                }
        print(target, "done", flush=True)
    (PAPER / "budget_ablation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
