"""Measure complete-input inference and independent capped searches on cached features."""

import argparse
import itertools
import json
from statistics import fmean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from modality_robustness import B, DS, PAPER, evaluate, readout, selections

CAP = 11
METHODS = ("tied", "unrestricted")
RESULTS = PAPER / "allocation_cost.json"


def save(report):
    temporary = RESULTS.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(RESULTS)


def load_training():
    sets = {domain: B.load_split(domain, "train") for domain in DS}
    return {d: (x, y, torch.from_numpy(y).to(B.dev)) for d, (x, y) in sets.items()}


def fit_head(x, labels):
    """Fit the same standardized, class-balanced probe used in block_search_permod."""
    mean, deviation = x.mean(0), x.std(0) + 1e-6
    normalized = (x - mean) / deviation
    weight = torch.zeros(x.shape[1] + 1, device=B.dev, requires_grad=True)
    balance = torch.where(labels == 1, 0.5 / (labels == 1).float().mean(),
                          0.5 / (labels == 0).float().mean())
    optimizer = torch.optim.LBFGS([weight], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = normalized @ weight[1:] + weight[0]
        loss = F.binary_cross_entropy_with_logits(logits, labels.float(), weight=balance)
        loss = loss + B.LAM * weight[1:].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return mean, deviation, weight.detach()


def measure_inference(train, allocation, report):
    import clip

    selected = selections()
    model = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(B.dev).eval().visual
    generator = torch.Generator(device=B.dev).manual_seed(0)
    images = torch.randn(3, 1, 3, 224, 224, device=B.dev, generator=generator)
    cases = {}
    heads = {}
    for target in DS:
        sources = [d for d in DS if d != target]
        labels = torch.cat([train[d][2] for d in sources])
        for name in (*METHODS, "search", "uniform", "fixed12", "fixed4"):
            configs = ([tuple(allocation[target][name]["blocks"])] if name in METHODS
                       else readout(name, target, selected))
            cases[target, name] = configs
            for config in configs:
                key = (target, config)
                if key not in heads:
                    x = torch.cat([B.feat(train[d][0], config) for d in sources])
                    mean, deviation, weight = fit_head(x, labels)
                    expected = B.probe(x, labels, x[:8])
                    actual = ((x[:8] - mean) / deviation @ weight[1:] + weight[0]).cpu().numpy()
                    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
                    heads[key] = mean, deviation, weight

    @torch.inference_mode()
    def score(target, configs):
        features = {}
        for m, image in enumerate(images):
            needed = {c[m] for c in configs}
            patches = model.conv1(image).flatten(2).permute(0, 2, 1)
            tokens = model.ln_pre(torch.cat([model.class_embedding.expand(1, 1, -1), patches],
                                            1) + model.positional_embedding)
            for depth, block in enumerate(model.transformer.resblocks, 1):
                tokens = block(tokens.permute(1, 0, 2)).permute(1, 0, 2)
                if depth in needed:
                    features[m, depth] = tokens[:, 1:].mean(1)
                if depth == max(needed):
                    break
        logits = []
        for config in configs:
            x = torch.cat([features[m, depth] for m, depth in enumerate(config)], dim=1)
            mean, deviation, weight = heads[target, config]
            logits.append((x - mean) / deviation @ weight[1:] + weight[0])
        return torch.stack(logits).mean(0)

    measurements = {case: [] for case in cases}
    order = list(cases)
    for repeat in range(3):
        for case in (order if repeat % 2 == 0 else reversed(order)):
            target, name = case
            configs = cases[case]
            for _ in range(20):
                score(target, configs)
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(200):
                score(target, configs)
            torch.cuda.synchronize()
            measurements[case].append(perf_counter() - start)
    for (target, name), seconds in measurements.items():
        configs = cases[target, name]
        encoder_gflops = 0.693633024 + 2.90790912 * sum(map(max, zip(*configs)))
        report["inference"].setdefault(name, {})[target] = {
            "blocks": configs, "encoder_GFLOPs": encoder_gflops,
            "seconds_per_200_triplets": seconds, "triplets_per_s": 200 / median(seconds),
        }
    save(report)
    print("Inference measurement complete", flush=True)


def measure_search(train, allocation, report, targets):
    all_configs = [c for c in itertools.product(range(1, 13), repeat=3) if sum(c) <= CAP]
    tied = [c for c in all_configs if c[1] == c[2]]
    assert (len(tied), len(all_configs)) == (25, 165)
    for index, target in enumerate(DS):
        if target not in targets:
            continue
        sources = [d for d in DS if d != target]
        folds = [(v, [d for d in sources if d != v]) for v in sources]

        def objective(config):
            scores = []
            for valid, fit in folds:
                x = torch.cat([B.feat(train[d][0], config) for d in fit])
                y = torch.cat([train[d][2] for d in fit])
                xv, yv, _ = train[valid]
                logits = B.probe(x, y, B.feat(xv, config))
                scores.append(evaluate(logits, yv)["HTER"])
            return fmean(scores), config

        methods = list(zip(METHODS, (tied, all_configs)))
        for name, candidates in (methods if index % 2 == 0 else reversed(methods)):
            results = report["search"].setdefault(name, {})
            if target in results:
                continue
            objective(candidates[0])
            torch.cuda.synchronize()
            start = perf_counter()
            error, config = min(map(objective, candidates))
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            archived = allocation[target][name]
            results[target] = {
                "seconds": elapsed, "candidates": len(candidates), "fold_fits": len(candidates) * len(folds),
                "blocks": config, "source_HTER": error, "archived_blocks": archived["blocks"],
                "archived_source_HTER": archived["source_HTER"],
            }
            save(report)
            print(name, target, f"{elapsed:.1f} s", config, f"source HTER {error:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inference", "search"), required=True)
    parser.add_argument("--targets", nargs="+", choices=DS, default=["C"],
                        help="Outer splits to time during the search stage (default: C)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required to reproduce the manuscript timings")
    torch.set_num_threads(1)
    report = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {
        "GPU": torch.cuda.get_device_name(), "torch": torch.__version__, "inference": {}, "search": {},
    }
    allocation = json.loads((PAPER / "budget_ablation.json").read_text(encoding="utf-8"))["11"]
    train = load_training()
    if args.stage == "inference":
        measure_inference(train, allocation, report)
    else:
        measure_search(train, allocation, report, args.targets)


if __name__ == "__main__":
    main()
