"""Separate exits, common exit, and block 12 with the frozen DINO encoder under Protocol 1 (Table 4).

All 1,728 triplets are candidates. The exits are fixed from the source domains before any target feature is loaded.
Writes results/dino.json.
"""

from statistics import fmean

import _path  # noqa: F401
from omsee.metrics import evaluate
from omsee.readout import (DS, RESULTS, features, fit, gflops, is_common, join, load_split, objective, read_folds,
                           score, select, write_json)


def main():
    chosen = {}
    for target in DS:
        errors = objective(read_folds(target, "dino"))
        chosen[target] = {"separate": select(errors), "common": select(errors, is_common), "block12": (12, 12, 12)}
    train = {d: load_split(d, "train", "dino") for d in DS}
    report = {}
    for target in DS:
        sources = [d for d in DS if d != target]
        x_test, y_test = load_split(target, "test", "dino")
        report[target] = {
            name: {"blocks": config, "GFLOPs": gflops(config),
                   **evaluate(score(fit(*join(train, sources, config)), features(x_test, config)), y_test)}
            for name, config in chosen[target].items()}
        print(target, {n: (e["blocks"], round(e["HTER"], 2)) for n, e in report[target].items()}, flush=True)
    print("mean", {n: round(fmean(report[t][n]["HTER"] for t in DS), 2) for n in ("separate", "common", "block12")})
    write_json(RESULTS / "dino.json", report)


if __name__ == "__main__":
    main()
