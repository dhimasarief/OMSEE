"""Re-evaluate the fixed frame-trained readouts using one probability per video."""

import argparse
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch
from scipy.special import expit

from clean_calibration import B, DS, CONDITIONS, rates, score_many, thresholds, validation_split
from modality_robustness import EXPERIMENTS, PAPER, evaluate, masks_for_seed, readout, selections
from selection_resampling import resampled_hter, subjects

BOOT = 2000
FAMILIES = ("shared", "tied_rgb_depth", "tied_rgb_ir", "tied", "unrestricted")
BASELINES = ("search", "uniform", "fixed12", "fixed4")
METRICS = ("HTER", "AUC", "TPR@FPR=1%")


class Videos:
    def __init__(self, domain, split, labels, indices=None, clusters=False):
        rows = subjects.rows_of(domain, split)
        if indices is not None:
            rows = [rows[i] for i in indices]
        assert np.array_equal(labels, [row[1] for row in rows])
        paths = [row[0][0].replace("\\", "/") for row in rows]
        keys = paths if domain == "P" else [path.rsplit("/", 2)[0] for path in paths]
        _, self.ids = np.unique(keys, return_inverse=True)
        self.counts = np.bincount(self.ids)
        hits = np.bincount(self.ids, weights=labels)
        assert np.all((hits == 0) | (hits == self.counts))
        self.labels = (hits > 0).astype(int)
        if clusters:
            who = subjects.subject_ids(domain, rows)
            groups = [None] * len(self.counts)
            for index, person in zip(self.ids, who):
                assert groups[index] is None or groups[index] == person
                groups[index] = person
            _, self.subject = np.unique(groups, return_inverse=True)

    def average(self, logits):
        return np.bincount(self.ids, weights=expit(np.asarray(logits, dtype=np.float64))) / self.counts


def metric(probability, labels):
    values = evaluate(probability, labels)
    return {n: float(values[n]) for n in METRICS}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cache_path(name):
    return EXPERIMENTS / "results" / name


def fit_many(train, sources, test, configs, conditions=CONDITIONS, mask=None, calibration=None):
    x = torch.cat([train[s][0] for s in sources])
    y = torch.from_numpy(np.concatenate([train[s][1] for s in sources])).to(B.dev)
    return score_many(configs, x, y, test, conditions, mask, calibration)


def report_one(target, folder, dino_cache):
    sources = [d for d in DS if d != target]
    train = {d: B.load_split(d, "train") for d in DS}
    xtest, labels = B.load_split(target, "test")
    videos = Videos(target, "test", labels, clusters=True)
    result = {"videos": len(videos.labels), "bona_fide": int(videos.labels.sum()),
              "subjects": int(videos.subject.max() + 1)}
    rng = np.random.default_rng(701 + DS.index(target))
    n = result["subjects"]
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)[:, videos.subject]
    assert np.all(weights[:, videos.labels == 0].sum(axis=1) > 0)
    assert np.all(weights[:, videos.labels == 1].sum(axis=1) > 0)
    allocation = read_json(PAPER / "budget_ablation.json")
    controls = read_json(PAPER / "compute_controls.json")
    selected = selections()
    fitting = torch.cat([train[d][0] for d in sources])
    outcomes = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(B.dev)
    saved = {}

    def single(blocks):
        config = tuple(blocks)
        if config not in saved:
            saved[config] = videos.average(
                score_many([config], fitting, outcomes, xtest, {"P1": ()})["P1"])
        return saved[config]

    def resample(p):
        return resampled_hter(p, videos.labels, weights)

    contrasts = {}
    with np.load(cache_path("block_strict") / "logits.npz") as raw:
        result["baseline"] = {mode: {cond: metric(videos.average(raw[f"{mode}__{cond}__{target}"]), videos.labels)
                                      for cond in (*CONDITIONS, "P2plus")} for mode in BASELINES}
        fixed = videos.average(raw[f"fixed4__P1__{target}"])
        result["allocation"] = {}
        for cap, targets in allocation.items():
            p = {n: single(targets[target][n]["blocks"]) for n in FAMILIES}
            result["allocation"][cap] = {n: metric(values, videos.labels) for n, values in p.items()}
            reference = resample(p["tied"])
            for name, values in {**p, "fixed4": fixed}.items():
                if name != "tied":
                    contrasts[f"P1_{cap}_{name}"] = reference - resample(values)
        result["controls"] = {}
        for name, item in controls[target]["readouts"].items():
            result["controls"][name] = metric(single(item["blocks"]), videos.labels)
        tied = tuple(allocation["11"][target]["tied"]["blocks"])
        result["tied"] = {condition: metric(videos.average(scores), videos.labels)
                          for condition, scores in score_many([tied], fitting, outcomes, xtest, CONDITIONS).items()}
        result["dropout"] = {name: [] for name in ("tied", *BASELINES)}
        masks = []
        for seed in range(5):
            source_masks = masks_for_seed(train, seed)
            mask = torch.cat([source_masks[d] for d in sources])
            masks.append(source_masks)
            distribution = {}
            for name in result["dropout"]:
                if seed == 0 and name != "tied":
                    scores = raw[f"{name}__P2plus__{target}"]
                else:
                    configs = [tied] if name == "tied" else readout(name, target, selected)
                    scores = score_many(configs, fitting, outcomes, xtest, {"P2plus": ()}, mask)["P2plus"]
                probability = videos.average(scores)
                result["dropout"][name].append(metric(probability, videos.labels))
                if name in ("tied", "search", "fixed4"):
                    distribution[name] = resample(probability)
            for name in ("search", "fixed4"):
                contrasts[f"P2plus_{seed}_{name}"] = distribution["tied"] - distribution[name]

    result["rgb"] = {}
    previous_rgb = read_json(PAPER / "modality_robustness.json")["rgb_only"][target]
    for name, row in previous_rgb.items():
        block = row["block"] - 1
        x = torch.cat([train[d][0][:, 0, block].float() for d in sources])
        result["rgb"][name] = metric(videos.average(B.probe(x, outcomes, xtest[:, 0, block].float())), videos.labels)
    del fitting

    # Hold out the same source subjects as the clean calibration experiment.
    partition = validation_split(train)
    fit = {d: (x[partition[d][0]], y[partition[d][0]]) for d, (x, y) in train.items()}
    reserved = {d: (x[partition[d][1]], y[partition[d][1]]) for d, (x, y) in train.items()}
    calibration = torch.cat([reserved[d][0] for d in sources])
    source_videos = {d: Videos(d, "train", reserved[d][1], partition[d][1]) for d in sources}
    source_labels = np.concatenate([source_videos[d].labels for d in sources])
    groups = np.cumsum([len(reserved[d][1]) for d in sources])[:-1]
    clean = read_json(PAPER / "clean_calibration.json")["targets"][target]
    result["clean"] = {}
    plot = {f"{target}_source_labels": source_labels, f"{target}_target_labels": videos.labels}
    fitmask = torch.cat([masks[0][d][partition[d][0]] for d in sources])
    for name, spec in clean.items():
        result["clean"][name] = {"blocks": spec["blocks"], "conditions": {}}
        for conditions, mask in ((CONDITIONS, None), ({"P2plus": ()}, fitmask)):
            scores = fit_many(fit, sources, xtest, spec["blocks"], conditions, mask, calibration)
            cal = np.concatenate([source_videos[d].average(v)
                                  for d, v in zip(sources, np.split(scores.pop("cal"), groups))])
            eer, low = thresholds(cal, source_labels)
            for condition, logits in scores.items():
                p = videos.average(logits)
                result["clean"][name]["conditions"][condition] = {
                    "source_eer": rates(p, videos.labels, eer), "source_apcer1": rates(p, videos.labels, low),
                    "ranking": metric(p, videos.labels), "calibration_AUC": metric(cal, source_labels)["AUC"],
                    "calibration_APCER": rates(cal, source_labels, low)["APCER"],
                    "thresholds": {"eer": float(eer), "apcer1": float(low) if np.isfinite(low) else None}}
                if condition == "P1":
                    plot[f"{target}_{name}_source"] = cal
                    plot[f"{target}_{name}_target"] = p

    # Score DINO using the original block allocations and identical video grouping.
    dino = read_json(PAPER / "dino_allocation.json")
    from dino_replication import load
    dtrain = {d: load(dino_cache, d, "train") for d in sources}
    dtest, dy = load(dino_cache, target, "test")
    assert np.array_equal(dy, labels)
    result["dino"] = {}
    saved = {}
    for cap, specs in dino.items():
        result["dino"][cap] = {}
        for name, item in specs[target].items():
            blocks = tuple(item["blocks"])
            if blocks not in saved:
                saved[blocks] = metric(videos.average(fit_many(dtrain, sources, dtest, [blocks],
                                                               {"P1": ()})["P1"]), labels=videos.labels)
            result["dino"][cap][name] = saved[blocks]
    np.savez_compressed(folder / f"{target}.npz", **contrasts, **plot)
    (folder / f"{target}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(target, "videos:", len(videos.labels), flush=True)


def protocol3():
    directory = cache_path("block_p3_strict")
    directions = read_json(directory / "p3_strict.json")
    prior = read_json(PAPER / "tied_readout.json")["splits"]
    result = {}
    for direction, info in directions.items():
        targets, sources = info["targets"], info["sources"]
        train = {d: B.load_split(d, "train") for d in sources}
        tests = [B.load_split(d, "test") for d in targets]
        blocks = [prior[direction]["blocks"]]
        tied = fit_many(train, sources, torch.cat([x for x, _ in tests]), blocks, {"P3": ()})["P3"]
        v = [Videos(d, "test", y) for d, (_, y) in zip(targets, tests)]
        cut = len(tests[0][1])
        with np.load(directory / f"logits_{direction}.npz") as archive:
            assert np.array_equal(archive["y"], np.concatenate([y for _, y in tests]))
            result[direction] = {}
            for n, logits in {**{n: archive[n] for n in BASELINES}, "tied": tied}.items():
                p = [g.average(s) for g, s in zip(v, np.split(logits, [cut]))]
                result[direction][n] = {
                    "pooled": metric(np.concatenate(p), np.concatenate([g.labels for g in v])),
                    **{d: metric(s, g.labels) for d, s, g in zip(targets, p, v)}}
    return result


def aggregate(folder):
    by_target = {d: read_json(folder / f"{d}.json") for d in DS}
    samples, plot = {}, {}
    for d in DS:
        with np.load(folder / f"{d}.npz") as archive:
            samples[d] = {k: archive[k] for k in archive if k.startswith(("P1_", "P2plus_"))}
            plot.update({k: archive[k] for k in archive if k not in samples[d]})
    rng = np.random.default_rng(799)
    domains = rng.integers(4, size=(4, BOOT))
    reps = rng.integers(BOOT, size=domains.shape)
    masks = rng.integers(5, size=(5, BOOT))
    p1, p2 = {}, {}
    ci = lambda x: np.quantile(x, (0.025, 0.975)).tolist()
    for cap in ("9", "11", "15"):
        p1[cap] = {}
        for name in (*FAMILIES[:3], "unrestricted", "fixed4"):
            key = f"P1_{cap}_{name}"
            draws = np.stack([samples[d][key] for d in DS])
            values = {}
            for d, row in by_target.items():
                other = row["baseline"]["fixed4"]["P1"] if name == "fixed4" else row["allocation"][cap][name]
                values[d] = row["allocation"][cap]["tied"]["HTER"] - other["HTER"]
            p1[cap][name] = {"per_target": values, "mean": fmean(values.values()),
                             "subject_ci": ci(draws.mean(0)), "dataset_subject_ci": ci(draws[domains, reps].mean(0))}
    for n in ("search", "fixed4"):
        draws = np.stack([[samples[d][f"P2plus_{i}_{n}"] for d in DS] for i in range(5)]).mean(1)
        values = [fmean(r["dropout"]["tied"][i]["HTER"] - r["dropout"][n][i]["HTER"]
                        for r in by_target.values()) for i in range(5)]
        p2[n] = {"per_seed": values, "mean": fmean(values), "sd": stdev(values),
                 "subject_ci": ci(draws.mean(0)), "mask_subject_ci": ci(draws[masks, np.arange(BOOT)].mean(0))}
    np.savez_compressed(folder / "video_calibration_scores.npz", **plot)
    report = {"targets": by_target, "P3": protocol3(), "P1_paired": p1, "P2plus_paired": p2}
    (PAPER / "video_evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--target", choices=DS)
    modes.add_argument("--aggregate", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(B.CACHE) / "video_evaluation")
    parser.add_argument("--dino-cache", type=Path, default=Path(B.CACHE) / "dino")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.target:
        report_one(args.target, args.cache, args.dino_cache)
    else:
        aggregate(args.cache)
