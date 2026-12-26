"""Encoder GFLOPs and throughput at batch size one in FP32 (Table 3). Needs a CUDA GPU.

Images are random and stay on the GPU. Each case has 20 warm-up runs, and the median of three runs of 200 is kept.
"""

from statistics import median
from time import perf_counter

import _path  # noqa: F401
import torch

from omsee.encoder import clip_embed, load_clip
from omsee.readout import (DS, RESULTS, fit, gflops, is_common, join, load_split, objective, read_folds, select,
                           write_json)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required")
    torch.set_num_threads(1)
    train = {d: load_split(d, "train") for d in DS}
    visual = load_clip("cuda")
    images = torch.randn(3, 1, 3, 224, 224, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    cases = {}
    for target in DS:
        errors = objective(read_folds(target))
        for name, config in {"separate": select(errors), "common": select(errors, is_common),
                             "block12": (12, 12, 12)}.items():
            cases[target, name] = config, fit(*join(train, [d for d in DS if d != target], config))
    del train

    @torch.inference_mode()
    def predict(config, head):
        means = []
        for image, depth in zip(images, config):
            tokens = clip_embed(visual, image)
            for block in list(visual.transformer.resblocks)[:depth]:
                tokens = block(tokens.permute(1, 0, 2)).permute(1, 0, 2)
            means.append(tokens[:, 1:].mean(1))
        mean, scale, w = head
        return (torch.cat(means, 1) - mean) / scale @ w[1:] + w[0]

    seconds = {case: [] for case in cases}
    for repeat in range(3):
        for case in (cases if repeat % 2 == 0 else reversed(list(cases))):
            for _ in range(20):
                predict(*cases[case])
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(200):
                predict(*cases[case])
            torch.cuda.synchronize()
            seconds[case].append(perf_counter() - start)
    report = {"GPU": torch.cuda.get_device_name(), "torch": torch.__version__, "targets": {t: {} for t in DS}}
    for (target, name), values in seconds.items():
        config = cases[target, name][0]
        report["targets"][target][name] = {"blocks": config, "GFLOPs": gflops(config),
                                           "seconds_per_200_triplets": values,
                                           "triplets_per_s": 200 / median(values)}
        print(target, name, config, f"{gflops(config):.2f} GFLOPs, {200 / median(values):.1f} triplets/s")
    write_json(RESULTS / "cost.json", report)


if __name__ == "__main__":
    main()
