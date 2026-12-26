"""Bootstrap intervals of the readout differences and AUC by attack type under Protocol 1 (CLIP).

The intervals resample test subjects within each target, or trials for PADISI-Face, and keep the four targets fixed.
They describe variation among the subjects of these targets, not across new domains. The AUC of an attack type uses
all bona fide samples of the target. The PADISI-Face list has no type labels. Writes results/intervals_and_attacks.json.
"""

import re

import _path  # noqa: F401
import numpy as np
from sklearn.metrics import roc_auc_score

from omsee.data import read_list
from omsee.metrics import evaluate
from omsee.readout import (DS, RESULTS, ROOT, features, fit, is_common, join, load_split, objective, read_folds,
                           score, select, write_json)
from omsee.subjects import resampled_hter, subject_ids

RESAMPLES = 2000
WMCA_TYPES = {  # instrument codes "<category>_<number>" as grouped in the FlexModal lists of MMDG++
    "glasses": {f"1_{i:02d}" for i in (1, 4, 5, 6, 7, 15, 16)},
    "rigid mask": {f"1_{i:02d}" for i in (2, 13, 14)} | {f"2_{i:02d}" for i in range(12, 18)},
    "fake head": {f"2_{i:02d}" for i in range(1, 8)},
    "paper mask": {f"2_{i:02d}" for i in range(8, 12)},
    "flexible mask": {"2_18"} | {f"2_{i:02d}" for i in range(75, 100)},
    "replay": {"3_05", "3_10", "3_15"} | {f"4_{i:02d}" for i in range(1, 19)},
    "print": {f"3_{i:02d}" for i in (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14)},
}


def attack_type(domain, path):
    parts = path.split("/")
    if domain == "W":
        code = "_".join(parts[2].split("_")[3:])
        return next(name for name, codes in WMCA_TYPES.items() if code in codes)
    if domain == "S":
        return "cut photograph " + re.match(r"\d+_(\w+)", parts[-3]).group(1)
    return "mask " + parts[-3].split("_")[2] if parts[1] == "CeFA-Mask" else "2D"


def analyze(logits, rows):
    """logits: {target: {readout: scores}}; rows: {target: [(paths, label), ...]} in list order."""
    report = {"targets": {}, "difference_from_separate_pp": {}}
    draws = {"common": [], "block12": []}
    points = {"common": [], "block12": []}
    for index, target in enumerate(DS):
        labels = np.array([label for _, label in rows[target]])
        clusters = range(len(labels)) if target == "P" else subject_ids(target, "test", labels, None)
        _, group = np.unique(list(clusters), return_inverse=True)
        n = group.max() + 1
        weights = np.random.default_rng(701 + index).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)[:, group]
        errors = {name: resampled_hter(s, labels, weights) for name, s in logits[target].items()}
        entry = {"clusters": int(n), "AUC_by_attack": {}}
        for name in draws:
            draws[name].append(errors[name] - errors["separate"])
            points[name].append(evaluate(logits[target][name], labels)["HTER"]
                                - evaluate(logits[target]["separate"], labels)["HTER"])
        if target != "P":
            types = np.array(["bona fide" if y else attack_type(target, p[0]) for p, y in rows[target]])
            for kind in sorted(set(types) - {"bona fide"}):
                keep = (types == kind) | (types == "bona fide")
                entry["AUC_by_attack"][kind] = {"samples": int((types == kind).sum()), **{
                    name: 100 * float(roc_auc_score(labels[keep], s[keep])) for name, s in logits[target].items()}}
        report["targets"][target] = entry
    for name in draws:
        report["difference_from_separate_pp"][name] = {
            "difference": float(np.mean(points[name])),
            "ci95": np.quantile(np.mean(draws[name], 0), (0.025, 0.975)).tolist()}
    return report


def main():
    chosen = {}
    for target in DS:
        errors = objective(read_folds(target))
        chosen[target] = {"separate": select(errors), "common": select(errors, is_common), "block12": (12, 12, 12)}
    train = {d: load_split(d, "train") for d in DS}
    logits, rows = {}, {}
    for target in DS:
        rows[target] = read_list(ROOT / "MMDG-Benchmark" / f"{target}-test.txt")
        x_test, y_test = load_split(target, "test")
        assert np.array_equal(y_test, [label for _, label in rows[target]])
        logits[target] = {name: score(fit(*join(train, [d for d in DS if d != target], config)),
                                      features(x_test, config)) for name, config in chosen[target].items()}
    report = analyze(logits, rows)
    write_json(RESULTS / "intervals_and_attacks.json", report)
    print(report["difference_from_separate_pp"])
    for target in DS:
        for kind, entry in report["targets"][target]["AUC_by_attack"].items():
            print(target, kind, {k: round(v, 2) for k, v in entry.items()})


if __name__ == "__main__":
    main()
