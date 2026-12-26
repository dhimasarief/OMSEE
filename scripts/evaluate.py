"""Evaluate the selected exits, the common exit, and block 12 under Protocols 1, 2, 2+, and 3.

The exits are fixed from the source domains before any target feature is loaded. Writes results/benchmark.json.
"""

from statistics import fmean, stdev

import _path  # noqa: F401
import numpy as np
import torch

from omsee.metrics import evaluate
from omsee.readout import (DIRECTIONS, DS, MISSING, RESULTS, features, fit, gflops, is_common, join, load_split,
                           objective, read_folds, score, select, training_masks, write_json)

SEEDS = range(5)


def configurations(split):
    errors = objective(read_folds(split))
    return {"separate": select(errors), "common": select(errors, is_common), "block12": (12, 12, 12)}


def main():
    chosen = {split: configurations(split) for split in (*DS, *DIRECTIONS)}
    train = {d: load_split(d, "train") for d in DS}
    masks = [training_masks(train, seed) for seed in SEEDS]
    report = {"targets": {}, "protocol3": {}}
    for target in DS:
        sources = [d for d in DS if d != target]
        x_test, y_test = load_split(target, "test")
        report["targets"][target] = {}
        for name, config in chosen[target].items():
            x, y = join(train, sources, config)
            test = features(x_test, config)
            head = fit(x, y)
            entry = {"blocks": config, "GFLOPs": gflops(config), "P1": evaluate(score(head, test), y_test)}
            for case, drop in MISSING.items():
                entry[f"P2_{case}"] = evaluate(score(head, test, drop), y_test)
            entry["P2plus"] = [evaluate(score(fit(x, y, torch.cat([m[d] for d in sources])), test), y_test)
                               for m in masks]
            report["targets"][target][name] = entry
        print(target, {n: round(e["P1"]["HTER"], 2) for n, e in report["targets"][target].items()}, flush=True)
    for direction, (sources, targets) in DIRECTIONS.items():
        tests = [load_split(d, "test") for d in targets]
        y_test = np.concatenate([y for _, y in tests])
        report["protocol3"][direction] = {}
        for name, config in chosen[direction].items():
            head = fit(*join(train, sources, config))
            logits = np.concatenate([score(head, features(x, config)) for x, _ in tests])
            report["protocol3"][direction][name] = {"blocks": config, "GFLOPs": gflops(config),
                                                    "pooled": evaluate(logits, y_test)}
    write_json(RESULTS / "benchmark.json", report)
    summarize(report)


def summarize(report):
    rows = report["targets"].values()
    for name in ("separate", "common", "block12"):
        p1 = fmean(r[name]["P1"]["HTER"] for r in rows)
        p2 = {c: fmean(r[name][f"P2_{c}"]["HTER"] for r in rows) for c in MISSING}
        plus = [fmean(r[name]["P2plus"][s]["HTER"] for r in rows) for s in SEEDS]
        p3 = fmean(d[name]["pooled"]["HTER"] for d in report["protocol3"].values())
        print(f"{name:9s} P1 {p1:.2f} | P2 " + " ".join(f"{c} {v:.2f}" for c, v in p2.items())
              + f" mean {fmean(p2.values()):.2f} | P2+ {fmean(plus):.2f}+-{stdev(plus):.2f} | P3 {p3:.2f}")


if __name__ == "__main__":
    main()
