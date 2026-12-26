"""Margin of the selected triplet and the winner after omitting each source fold (Table 6). Needs no GPU."""

from statistics import fmean

import _path  # noqa: F401
from omsee.readout import DS, RESULTS, objective, read_folds, select, write_json


def main():
    report = {}
    for target in DS:
        folds = read_folds(target)
        errors = objective(folds)
        winner = select(errors)
        runner_up = select(errors, lambda c: c != winner)
        omitted = {}
        for source in (d for d in DS if d != target):
            omitted[source] = select({c: fmean(v for d, v in f.items() if d != source) for c, f in folds.items()})
        report[target] = {"winner": winner, "runner_up": runner_up,
                          "margin_pp": errors[runner_up] - errors[winner], "omit": omitted}
        print(target, report[target])
    write_json(RESULTS / "selection_stability.json", report)


if __name__ == "__main__":
    main()
