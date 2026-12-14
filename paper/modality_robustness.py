"""Run the five-seed Protocol 2+ study, RGB-only controls, and Protocol 3 breakdown."""

import json
import sys
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch

PAPER = Path(__file__).resolve().parent
EXPERIMENTS = PAPER.parent
sys.path.insert(0, str(EXPERIMENTS / "tools"))

from strict_protocols import B, P, DS, evaluate, readout, selections

READOUTS = ("search", "uniform", "fixed12", "fixed4")
METRICS = ("HTER", "AUC")


def fit_metrics(scores, labels, threshold=None):
    result = evaluate(scores, labels, threshold=threshold)
    return {metric: result[metric] for metric in METRICS}


def masks_for_seed(training, seed):
    generator = torch.Generator().manual_seed(seed)
    result = {}
    for dataset in DS:
        n = len(training[dataset][1])
        result[dataset] = torch.cat([torch.zeros(n, 1, dtype=torch.bool),
                                     torch.rand(n, 2, generator=generator) < 0.7], dim=1).to(B.dev)
    return result


def rgb_features(split, depth):
    return split[0][:, 0, depth - 1].float()


def rgb_readout(training, test, sources, blocks):
    def fit(depth, fitting, validation):
        xtr = torch.cat([rgb_features(training[s], depth) for s in fitting])
        ytr = torch.from_numpy(np.concatenate([training[s][1] for s in fitting])).to(B.dev)
        scores = B.probe(xtr, ytr, rgb_features(validation, depth))
        return fit_metrics(scores, validation[1])

    objectives = {}
    for depth in range(1, 13):
        objectives[depth] = fmean(
            fit(depth, [s for s in sources if s != v], training[v])["HTER"] for v in sources
        )
    selected = min(objectives, key=lambda depth: (objectives[depth], depth))
    results = {}
    for name, depth in {"selected": selected, "matched": blocks, "fixed12": 12}.items():
        results[name] = {"block": depth, "source_HTER": objectives[depth], **fit(depth, sources, test)}
    return results


def p3_breakdown(label_cache):
    directory = EXPERIMENTS / "results" / "block_p3_strict"
    original = json.loads((directory / "p3_strict.json").read_text())
    fixed = json.loads((PAPER / "source_thresholds.json").read_text())["per_target"]["P3"]
    result = {}
    for direction, spec in original.items():
        result[direction] = {}
        with np.load(directory / f"logits_{direction}.npz") as z:
            assert np.array_equal(z["y"], np.concatenate([label_cache[d] for d in spec["targets"]]))
            start = 0
            for target in spec["targets"]:
                labels = label_cache[target]
                end = start + len(labels)
                result[direction][target] = {
                    name: {
                        **fit_metrics(z[name][start:end], labels),
                        "source_fixed_HTER": fit_metrics(
                            z[name][start:end], labels, fixed[name][direction]["threshold"])["HTER"],
                    }
                    for name in READOUTS
                }
                start = end
    return result


def summarize_draws(draws):
    def summary(values):
        return {"mean": fmean(values), "sd": stdev(values)}

    result = {}
    for name in READOUTS:
        result[name] = {
            target: {metric: summary([draw[name][target][metric] for draw in draws]) for metric in METRICS}
            for target in DS
        }
        result[name]["average"] = {
            metric: summary([fmean(draw[name][t][metric] for t in DS) for draw in draws]) for metric in METRICS
        }
    return result


def main():
    train = {dataset: B.load_split(dataset, "train") for dataset in DS}
    configs = selections()
    seeds = range(5)
    masks = [masks_for_seed(train, seed) for seed in seeds]
    draws = [{name: {} for name in READOUTS} for _ in seeds]
    rgb = {}
    label_cache = {}
    for target in DS:
        sources = [d for d in DS if d != target]
        test = B.load_split(target, "test")
        label_cache[target] = test[1]
        xtr = torch.cat([train[d][0] for d in sources])
        outcomes = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(B.dev)
        for seed, by_dataset in enumerate(masks):
            mask = torch.cat([by_dataset[d] for d in sources])
            for name in READOUTS:
                scores = P.readout_logits(readout(name, target, configs), xtr, outcomes, test[0], trmiss=mask)
                draws[seed][name][target] = fit_metrics(scores, test[1])
        del xtr
        rgb[target] = rgb_readout(train, test, sources, configs[target]["search"][0])
        print(target, "done", flush=True)
    report = {"seeds": list(seeds), "draws": draws, "protocol2plus": summarize_draws(draws),
              "rgb_only": rgb, "protocol3": p3_breakdown(label_cache)}
    (PAPER / "modality_robustness.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
