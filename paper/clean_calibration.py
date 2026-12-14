"""Select blocks and fit heads without access to the source calibration subjects."""

import argparse
import itertools
import json
import tempfile
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sklearn.metrics import roc_curve

from tied_readout import B, DS, PAPER, evaluate, masks_for_seed, metrics, rates, score_many, validation_split

CAP = 11
CONFIGS = [c for c in itertools.product(range(1, 13), repeat=3) if sum(c) <= CAP]
FAMILIES = {"shared": lambda c: c[0] == c[1] == c[2],
            "tied": lambda c: c[1] == c[2], "unrestricted": lambda c: True}
CONDITIONS = {"P1": (), "P2_D": ("depth",), "P2_I": ("ir",), "P2_DI": ("depth", "ir")}


def split_sources(data):
    partitions = validation_split(data)
    fit = {d: (x[partitions[d][0]], y[partitions[d][0]]) for d, (x, y) in data.items()}
    reserved = {d: (x[partitions[d][1]], y[partitions[d][1]]) for d, (x, y) in data.items()}
    return partitions, fit, reserved


def score_folds(fit, output, start, stop):
    pairs = list(itertools.combinations(DS, 2))
    labels = {pair: torch.from_numpy(np.concatenate([fit[d][1] for d in pair])).to(B.dev) for pair in pairs}
    completed = read_folds([output])
    with output.open("a", encoding="utf-8") as file:
        for c in CONFIGS[start:stop]:
            if c in completed:
                continue
            features = {d: B.feat(fit[d][0], c) for d in DS}
            values = {}
            for pair in pairs:
                a, b = [d for d in DS if d not in pair]
                xtr = torch.cat([features[d] for d in pair])
                scores = B.probe(xtr, labels[pair], torch.cat([features[a], features[b]]))
                cut = len(fit[a][1])
                values[b + a] = evaluate(scores[:cut], fit[a][1])["HTER"]
                values[a + b] = evaluate(scores[cut:], fit[b][1])["HTER"]
            file.write(json.dumps({"config": c, "folds": values}) + "\n")
            file.flush()


def read_folds(paths):
    rows = {}
    for path in paths:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                config = tuple(row["config"])
                assert config not in rows and len(row["folds"]) == 12
                rows[config] = row["folds"]
    return rows


def select(rows, target, sources):
    choices = {}
    for name, accepts in FAMILIES.items():
        eligible = [c for c in CONFIGS if accepts(c)]
        choices[name] = [min(eligible, key=lambda c: (fmean(rows[c][target + s] for s in sources), c))]
    choices["fixed12"] = [(12, 12, 12)]
    choices["fixed4"] = [(b, b, b) for b in (3, 6, 9, 12)]
    return choices


def thresholds(scores, labels):
    eer = evaluate(scores, labels)["thr"]
    fpr, _, candidates = roc_curve(labels, scores, drop_intermediate=False)
    low = candidates[np.flatnonzero(fpr <= 0.01)[-1]]
    assert rates(scores, labels, low)["APCER"] <= 1 + 1e-12
    return eer, low


def finalize(data, partitions, fit, reserved, rows, cache):
    assert set(rows) == set(CONFIGS), f"{len(rows)} of {len(CONFIGS)} configurations available"
    output = {"cap_blocks": CAP, "subjects": {d: list(p[2:]) for d, p in partitions.items()},
              "targets": {}, "selection_reuse_control": {}}
    earlier = json.loads((PAPER / "budget_ablation.json").read_text(encoding="utf-8"))[str(CAP)]
    logits = {}
    masks = masks_for_seed(data, 0)
    for target in DS:
        sources = [d for d in DS if d != target]
        choices = select(rows, target, sources)
        xfit = torch.cat([fit[d][0] for d in sources])
        yfit = torch.from_numpy(np.concatenate([fit[d][1] for d in sources])).to(B.dev)
        calibration = torch.cat([reserved[d][0] for d in sources])
        ycal = np.concatenate([reserved[d][1] for d in sources])
        xtest, ytest = B.load_split(target, "test")
        mask = torch.cat([masks[d][partitions[d][0]] for d in sources])
        logits[f"{target}_source_labels"] = ycal
        logits[f"{target}_target_labels"] = ytest
        results = {}
        for name, heads in choices.items():
            scores = score_many(heads, xfit, yfit, xtest, CONDITIONS, calibration=calibration)
            dropout = score_many(heads, xfit, yfit, xtest, {"P2plus": ()}, mask, calibration)
            results[name] = {"blocks": heads, "conditions": {}}
            for batch in (scores, dropout):
                cal = batch.pop("cal")
                eer, low = thresholds(cal, ycal)
                for condition, values in batch.items():
                    results[name]["conditions"][condition] = {
                        "thresholds": {k: float(v) if np.isfinite(v) else None
                                       for k, v in (("eer", eer), ("apcer1", low))},
                        "source_eer": rates(values, ytest, eer), "source_apcer1": rates(values, ytest, low),
                        "calibration_AUC": evaluate(cal, ycal)["AUC"],
                        "calibration_APCER": rates(cal, ycal, low)["APCER"],
                        "ranking": metrics(values, ytest),
                    }
                    if condition == "P1":
                        logits[f"{target}_{name}_source"] = cal
                        logits[f"{target}_{name}_target"] = values
        output["targets"][target] = results
        control = {}
        for method in FAMILIES:
            previous = tuple(earlier[target][method]["blocks"])
            if [previous] == choices[method]:
                details = results[method]["conditions"]["P1"]
                control[method] = {"blocks": previous, "source_eer": details["source_eer"],
                                   "source_apcer1": details["source_apcer1"]}
                continue
            old = score_many([previous], xfit, yfit, xtest, {"P1": ()}, calibration=calibration)
            eer, low = thresholds(old["cal"], ycal)
            control[method] = {"blocks": previous, "source_eer": rates(old["P1"], ytest, eer),
                               "source_apcer1": rates(old["P1"], ytest, low)}
        output["selection_reuse_control"][target] = control
        print(target, choices, flush=True)
    np.savez_compressed(cache / "scores.npz", **logits)
    (PAPER / "clean_calibration.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--shard", type=int, nargs=2)
    modes.add_argument("--finalize", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "paper_tifs_clean_calibration")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    data = {d: B.load_split(d, "train") for d in DS}
    partitions, fit, reserved = split_sources(data)
    if args.shard is not None:
        start, stop = args.shard
        assert 0 <= start < stop <= len(CONFIGS)
        score_folds(fit, args.cache / f"folds_{start}_{stop}.jsonl", start, stop)
    else:
        finalize(data, partitions, fit, reserved, read_folds(sorted(args.cache.glob("folds_*.jsonl"))), args.cache)


if __name__ == "__main__":
    main()
