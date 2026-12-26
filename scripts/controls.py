"""Exit configurations with the DINO encoder, and with CLIP under limits on the number of executed blocks.

The DINO results are the lower group of Protocol 1 in Table 4. The CLIP limits are additional controls that the paper
does not report. For CLIP without a limit, see evaluate.py.

Separate exits, depth and IR sharing one exit, and one common exit are selected with the same source-only objective.
Writes results/controls_<encoder>.json. With --bootstrap, also resamples targets and test subjects to obtain the
95% interval of the difference between the shared depth/IR structure and the common exit (CLIP, 11 blocks).
"""

import argparse
from statistics import fmean

import _path  # noqa: F401
import numpy as np

from omsee.data import load_paths_config
from omsee.metrics import evaluate
from omsee.readout import (DS, RESULTS, ROOT, features, fit, gflops, is_common, is_shared_auxiliary, join,
                           load_split, objective, read_folds, score, select, write_json)
from omsee.subjects import resampled_hter, subject_ids

FAMILIES = {"separate": lambda c: True, "shared_depth_ir": is_shared_auxiliary, "common": is_common}
RESAMPLES = 2000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("clip", "dino"), default="clip")
    parser.add_argument("--limits", type=int, nargs="+", help="default: 9 11 15 for CLIP and 11 for DINO")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    limits = args.limits or ([9, 11, 15] if args.encoder == "clip" else [11])
    if args.bootstrap and (args.encoder != "clip" or 11 not in limits):
        parser.error("--bootstrap needs the CLIP encoder and the 11-block limit")
    errors = {t: objective(read_folds(t, args.encoder, max(limits))) for t in DS}
    chosen = {(limit, t, name): select(errors[t], lambda c: sum(c) <= limit and accept(c))
              for limit in limits for t in DS for name, accept in FAMILIES.items()}
    train = {d: load_split(d, "train", args.encoder) for d in DS}
    report = {limit: {t: {} for t in DS} for limit in limits}
    draws = []
    for index, target in enumerate(DS):
        sources = [d for d in DS if d != target]
        x_test, y_test = load_split(target, "test", args.encoder)
        logits = {}
        for limit in limits:
            for name in FAMILIES:
                config = chosen[limit, target, name]
                if config not in logits:
                    logits[config] = score(fit(*join(train, sources, config)), features(x_test, config))
                report[limit][target][name] = {"blocks": config, "source_HTER": errors[target][config],
                                               **evaluate(logits[config], y_test), "GFLOPs": gflops(config)}
        if args.bootstrap:
            paths = load_paths_config(ROOT / "configs" / "paths.json")
            _, group = np.unique(subject_ids(target, "test", y_test, paths), return_inverse=True)
            n = group.max() + 1
            weights = np.random.default_rng(701 + index).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)[:, group]
            shared, common = (resampled_hter(logits[chosen[11, target, name]], y_test, weights)
                              for name in ("shared_depth_ir", "common"))
            draws.append(shared - common)
    for limit in limits:
        print(limit, {n: round(fmean(report[limit][t][n]["HTER"] for t in DS), 2) for n in FAMILIES}, flush=True)
    write_json(RESULTS / f"controls_{args.encoder}.json", report)
    if args.bootstrap:
        rng = np.random.default_rng(799)
        domains = rng.integers(4, size=(4, RESAMPLES))
        picks = rng.integers(RESAMPLES, size=domains.shape)
        interval = np.quantile(np.stack(draws)[domains, picks].mean(0), (0.025, 0.975)).tolist()
        difference = fmean(report[11][t]["shared_depth_ir"]["HTER"] - report[11][t]["common"]["HTER"] for t in DS)
        write_json(RESULTS / "bootstrap.json", {"comparison": "shared_depth_ir - common, CLIP, 11 blocks",
                                                "difference_pp": difference, "ci95": interval})
        print("shared depth/IR - common:", round(difference, 2), [round(v, 2) for v in interval])


if __name__ == "__main__":
    main()
