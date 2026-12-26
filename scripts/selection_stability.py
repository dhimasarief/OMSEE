"""Margin of the selected triplet and the winner after omitting each source fold (Table 6). Needs no GPU.

For each omission, also reports the rank of the original winner and its advantage over the best common exit.
"""

from statistics import fmean

import _path  # noqa: F401
from omsee.readout import DS, RESULTS, is_common, objective, read_folds, select, write_json


def main():
    report = {}
    for target in DS:
        folds = read_folds(target)
        errors = objective(folds)
        winner = select(errors)
        runner_up = select(errors, lambda c: c != winner)
        omitted = {}
        for source in (d for d in DS if d != target):
            reduced = {c: fmean(v for d, v in f.items() if d != source) for c, f in folds.items()}
            omitted[source] = {"winner": select(reduced),
                               "rank_of_original": 1 + sum(v < reduced[winner] for v in reduced.values()),
                               "advantage_over_common_pp": reduced[select(reduced, is_common)] - reduced[winner]}
        report[target] = {"winner": winner, "runner_up": runner_up,
                          "margin_pp": errors[runner_up] - errors[winner], "omit": omitted}
        print(target, report[target])
    write_json(RESULTS / "selection_stability.json", report)


if __name__ == "__main__":
    main()
