"""Evaluate a fixed-budget tied readout and same-head source calibration."""

import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupShuffleSplit

from modality_robustness import B, P, DS, EXPERIMENTS, PAPER, evaluate, readout, masks_for_seed, selections
import block_baseline as subjects

CONDITIONS = {"P1": (), "P2_D": ("depth",), "P2_I": ("ir",), "P2_DI": ("depth", "ir"), "P2plus": ()}
CALIBRATION_READOUTS = ("tied", "search", "uniform", "fixed12", "fixed4")
BUDGET_BLOCKS = 11


def choose(path, folds):
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    valid = (r for r in rows if r["cfg"][1] == r["cfg"][2] and sum(r["cfg"]) <= BUDGET_BLOCKS)
    return min(valid, key=lambda r: (fmean(r["folds"][folds]), r["cfg"]))["cfg"]


def validation_split(data):
    split = {}
    for d, (_, y) in data.items():
        rows = subjects.rows_of(d, "train")
        assert np.array_equal(y, [label for _, label in rows]), d
        groups = np.asarray(subjects.subject_ids(d, rows))
        candidates = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=0).split(y, groups=groups)
        train, val = next((f, v) for f, v in candidates if len(np.unique(y[f])) == len(np.unique(y[v])) == 2)
        assert not set(groups[train]) & set(groups[val])
        split[d] = (train, val, len(set(groups[train])), len(set(groups[val])))
    return split


def score_many(configs, fit, yfit, test, drops, mask=None, calibration=None):
    """Fit each head once, scoring calibration and all missing-input patterns together."""
    all_heads = []
    for config in configs:
        xfit = B.feat(fit, config)
        features = B.feat(test, config)
        mean = xfit.mean(0)
        batches = {}
        if calibration is not None:
            batches["cal"] = B.feat(calibration, config)
        for condition, drop in drops.items():
            x = features.clone() if drop else features
            for modality in drop:
                start = 768 * P.MODS.index(modality)
                x[:, start:start + 768] = mean[start:start + 768]
            batches[condition] = x
        logits = P.probe(xfit, yfit, torch.cat(list(batches.values())), trmiss=mask)
        all_heads.append(np.split(logits, np.cumsum([len(x) for x in batches.values()])[:-1]))
    return {key: np.mean([head[i] for head in all_heads], axis=0) for i, key in enumerate(batches)}


def rates(scores, y, threshold):
    predicted = scores.astype(np.float64) >= threshold
    apcer = 100 * predicted[y == 0].mean()
    bpcer = 100 * (~predicted[y == 1]).mean()
    return {"HTER": (apcer + bpcer) / 2, "APCER": apcer, "BPCER": bpcer}


def metrics(scores, y):
    result = evaluate(scores, y)
    return {key: result[key] for key in ("HTER", "AUC", "TPR@FPR=1%")}


def evaluate_split(sources, configs, train, validation, test, labels, masks, conditions):
    fit = torch.cat([train[d][0] for d in sources])
    yfit = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(B.dev)
    standard = {k: v for k, v in conditions.items() if k != "P2plus"}
    assert standard
    full = {k: metrics(s, labels) for k, s in score_many(configs["tied"], fit, yfit, test, standard).items()}
    if "P2plus" in conditions:
        full["P2plus"] = []
        for by_dataset in masks:
            mask = torch.cat([by_dataset[d] for d in sources])
            scores = score_many(configs["tied"], fit, yfit, test, {"P2plus": ()}, mask)["P2plus"]
            full["P2plus"].append(metrics(scores, labels))
    del fit

    heldout_fit = torch.cat([train[d][0][validation[d][0]] for d in sources])
    heldout_y = torch.from_numpy(np.concatenate([train[d][1][validation[d][0]] for d in sources])).to(B.dev)
    val_features = torch.cat([train[d][0][validation[d][1]] for d in sources])
    val_labels = np.concatenate([train[d][1][validation[d][1]] for d in sources])
    fixed = {}
    for name, heads in configs.items():
        batches = [score_many(heads, heldout_fit, heldout_y, test, standard, calibration=val_features)]
        if "P2plus" in conditions:
            mask = torch.cat([masks[0][d][validation[d][0]] for d in sources])
            batches.append(score_many(heads, heldout_fit, heldout_y, test, {"P2plus": ()},
                                      mask, calibration=val_features))
        fixed[name] = {}
        for scores in batches:
            cal = scores.pop("cal")
            eer = evaluate(cal, val_labels)["thr"]
            fpr, _, thresholds = roc_curve(val_labels, cal, drop_intermediate=False)
            low = thresholds[np.flatnonzero(fpr <= 0.01)[-1]]
            for condition, target_scores in scores.items():
                fixed[name][condition] = {
                    "EER": rates(target_scores, labels, eer),
                    "APCER1": rates(target_scores, labels, low),
                    "source_APCER_at_APCER1": rates(cal, val_labels, low)["APCER"],
                    "target_ranking": metrics(target_scores, labels),
                }
    return {"blocks": configs["tied"][0], "full_source": full, "same_head": fixed}


def main():
    train = {d: B.load_split(d, "train") for d in DS}
    holdout = validation_split(train)
    original = selections()
    masks = [masks_for_seed(train, seed) for seed in range(5)]
    results = EXPERIMENTS / "results"
    grid = results / "block_exhaustive" / "loso_all.jsonl"
    p3 = results / "block_p3_strict"
    directions = json.loads((p3 / "p3_strict.json").read_text(encoding="utf-8"))
    report = {"validation_subjects": {d: list(s[2:]) for d, s in holdout.items()}, "splits": {}}
    for i, d in enumerate(DS):
        configs = {name: readout(name, d, original) for name in CALIBRATION_READOUTS if name != "tied"}
        configs["tied"] = [choose(grid, slice(3 * i, 3 * i + 3))]
        test, y = B.load_split(d, "test")
        report["splits"][d] = evaluate_split([s for s in DS if s != d], configs, train, holdout,
                                             test, y, masks, CONDITIONS)
        print(d, report["splits"][d]["blocks"], flush=True)
    for direction, info in directions.items():
        selection = {direction: {"search": info["selected"]["search"], "uniform": info["selected"]["uniform"][0]}}
        configs = {name: readout(name, direction, selection) for name in CALIBRATION_READOUTS if name != "tied"}
        configs["tied"] = [choose(p3 / f"search_{direction}.jsonl", slice(None))]
        tests = [B.load_split(d, "test") for d in info["targets"]]
        test = torch.cat([x for x, _ in tests])
        y = np.concatenate([y for _, y in tests])
        report["splits"][direction] = evaluate_split(info["sources"], configs, train, holdout, test, y, [], {"P3": ()})
        print(direction, report["splits"][direction]["blocks"], flush=True)
    (PAPER / "tied_readout.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
