"""Select the exits with TPE and compare the result with the exhaustive winner.

Protocol 1: five runs of 512 trials per target; the triplet with the lowest source error over the runs is kept.
Protocol 3: one run of 1,728 trials per direction, started from (9, 1, 1).
For Table 5 the Protocol 1 runs are continued to 1,728 trials and recorded after 128, 512, and 1,728 trials.

By default the source errors are read from results/source_folds. Use --live to fit the readouts during the search,
which needs the cached training features but not the exhaustive scores. Use --evaluate to add the target HTER and AUC
of every recorded Protocol 1 triplet, which also needs the cached features.
"""

import argparse
from statistics import fmean

import _path  # noqa: F401
import optuna

from omsee.metrics import evaluate
from omsee.readout import (DIRECTIONS, DS, MODALITIES, RESULTS, features, fit, join, load_split, objective,
                           read_folds, score, select, source_error, write_json)

RECORD = (128, 512, 1728)


def run(error, seed, trials, start=None):
    """Return {step: (selected triplet, distinct triplets scored)}."""
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    if start is not None:
        study.enqueue_trial(dict(zip(MODALITIES, start)))
    seen, record = {}, {}
    for step in range(1, trials + 1):
        trial = study.ask()
        config = tuple(trial.suggest_int(m, 1, 12) for m in MODALITIES)
        if config not in seen:
            seen[config] = error(config)
        study.tell(trial, seen[config])
        if step in RECORD:
            record[step] = (select(seen), len(seen))
    return record


def error_function(split, sources, live, data):
    if not live:
        return objective(read_folds(split)).__getitem__
    data.update({d: load_split(d, "train") for d in sources if d not in data})
    known = {}

    def error(config):
        if config not in known:
            known[config] = fmean(source_error(data, sources, config).values())
        return known[config]

    return error


def add_target_results(report, data):
    """Target results are computed only after every search has finished."""
    data.update({d: load_split(d, "train") for d in DS if d not in data})
    for target, entry in report["protocol1"].items():
        x_test, y_test = load_split(target, "test")
        results = {}
        for snapshot in (s for r in entry["runs"].values() for s in r.values()):
            config = snapshot["blocks"]
            if config not in results:
                head = fit(*join(data, [d for d in DS if d != target], config))
                results[config] = evaluate(score(head, features(x_test, config)), y_test)
            snapshot["target"] = results[config]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = {}
    report = {"optuna": optuna.__version__, "protocol1": {}, "protocol3": {}}
    for target in DS:
        error = error_function(target, [d for d in DS if d != target], args.live, data)
        runs = {seed: run(error, seed, max(RECORD)) for seed in range(5)}
        # The method uses the state of the five runs after 512 trials.
        best = min((r[512][0] for r in runs.values()), key=lambda c: (error(c), c))
        report["protocol1"][target] = {"selected": best, "source_HTER": error(best), "runs": {
            seed: {step: {"blocks": c, "source_HTER": error(c), "distinct": n} for step, (c, n) in r.items()}
            for seed, r in runs.items()}}
        print(target, best, f"{error(best):.2f}", flush=True)
    for direction, (sources, _) in DIRECTIONS.items():
        error = error_function(direction, sources, args.live, data)
        best, distinct = run(error, 0, 1728, start=(9, 1, 1))[1728]
        report["protocol3"][direction] = {"selected": best, "source_HTER": error(best), "distinct": distinct}
        print(direction, best, f"{error(best):.2f}", "distinct", distinct, flush=True)
    if args.evaluate:
        add_target_results(report, data)
    write_json(RESULTS / "tpe.json", report)
    if not args.live:
        for split, entry in {**report["protocol1"], **report["protocol3"]}.items():
            winner = select(objective(read_folds(split)))
            print(split, "matches the exhaustive winner:", entry["selected"] == winner)


if __name__ == "__main__":
    main()
