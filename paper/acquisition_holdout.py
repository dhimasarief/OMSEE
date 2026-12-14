"""Evaluate frozen allocation choices on the unused MMDG WMCA validation cohort."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

from budget_ablation import B, DS, EXPERIMENTS, PAPER, evaluate

ROOT = EXPERIMENTS
sys.path.insert(0, str(ROOT / "tools"))
from block_search import block_means
from lsts.data import MultiModalFAS, load_paths_config, read_list


def video(row):
    return row[0][0].split("/")[2]


class ThermalWMCA(MultiModalFAS):
    """Replace the normal RealSense IR input with the stored Seek thermal channel."""

    def _load_wmca(self, path):
        import h5py

        images = super()._load_wmca(path)
        parts = path.split("/")
        frame = int(Path(parts[-1]).stem)
        with h5py.File(self.h5_cdit[parts[-3]], "r") as f:
            if f"Frame_{frame}" not in f:
                stored = [int(k.split("_")[1]) for k in f if k.startswith("Frame_")]
                frame = min(stored, key=lambda n: (abs(n - frame), -n))
            samples = f[f"Frame_{frame}/array"]
            assert samples.shape[0] == 4
            images[2] = Image.fromarray(samples[3]).convert("RGB")
        return images


def load_holdout(metadata, thermal):
    bench = ROOT / "MMDG-Benchmark"
    dataset_class = ThermalWMCA if thermal else MultiModalFAS
    ds = dataset_class("W", "val", load_paths_config(ROOT / "configs/paths.json"), bench)
    earlier = {video(row) for split in ("train", "test") for row in read_list(bench / f"W-{split}.txt")}
    with metadata.open(newline="", encoding="utf-8") as f:
        info = {Path(row["filepath"]).name: row for row in csv.DictReader(f)}
    ids = [video(row) for row in ds.rows]
    assert not set(ids) & earlier
    assert not {info[v]["client_id"] for v in ids} & {info[v]["client_id"] for v in earlier}
    labels = [row[1] for row in ds.rows]
    assert all((info[v]["label"] == "bonafide") == bool(label) for v, label in zip(ids, labels))
    periods = {v: datetime.strptime(info[v]["filepath"].split("/")[1], "%d.%m.%y").strftime("%Y-%m")
               for v in set(ids)}
    return ds, ids, labels, periods, len({info[v]["client_id"] for v in ids})


@torch.inference_mode()
def features(ds, workers):
    encoder, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    model = encoder.visual.float().to(B.dev).eval()
    result = []
    for x, _, _ in DataLoader(ds, batch_size=64, num_workers=workers):
        images = torch.stack([x[m] for m in ("rgb", "depth", "ir")], dim=1).flatten(0, 1).to(B.dev)
        result.append(block_means(model, images, model.transformer.resblocks[0].attn.num_heads)
                      .reshape(-1, 3, 12, 768).half())
    return torch.cat(result)


def main(metadata, workers, thermal):
    allocation = json.loads((PAPER / "budget_ablation.json").read_text(encoding="utf-8"))["11"]["W"]
    locked = {family: tuple(row["blocks"]) for family, row in allocation.items()}
    ds, ids, labels, periods, n_clients = load_holdout(metadata, thermal)
    xtest = features(ds, workers)
    sources = [d for d in DS if d != "W"]
    train = {d: B.load_split(d, "train") for d in sources}
    yfit = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(B.dev)
    groups = defaultdict(list)
    for i, v in enumerate(ids):
        groups[v].append(i)
    by_video = sorted(groups)
    y_video = np.array([labels[groups[v][0]] for v in by_video])
    assert all(labels[i] == label for v, label in zip(by_video, y_video) for i in groups[v])
    partitions = {"all": np.arange(len(by_video))}
    for period in sorted(set(periods.values())):
        take = np.array([i for i, v in enumerate(by_video) if periods[v] == period])
        if min(np.bincount(y_video[take], minlength=2)) >= 10:
            partitions[period] = take
    report = {"thermal": thermal, "frames": len(ds), "videos": len(by_video), "clients": n_clients,
              "strata": {n: {"bonafide": int(y_video[ii].sum()), "attacks": int((1 - y_video[ii]).sum())}
                         for n, ii in partitions.items()}, "families": {}}
    for family, config in locked.items():
        xfit = torch.cat([B.feat(train[d][0], config) for d in sources])
        logits = B.probe(xfit, yfit, B.feat(xtest, config))
        video_scores = np.array([logits[groups[v]].mean() for v in by_video])
        results = {}
        for name, take in partitions.items():
            result = evaluate(video_scores[take], y_video[take])
            results[name] = {k: result[k] for k in ("HTER", "AUC")}
        frame = evaluate(logits, np.array(labels))
        report["families"][family] = {"blocks": config, "video": results,
            "frame": {k: frame[k] for k in ("HTER", "AUC")}}
        print(family, config, results, flush=True)
    output = "thermal_holdout.json" if thermal else "acquisition_holdout.json"
    (PAPER / output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thermal", action="store_true")
    args = parser.parse_args()
    main(args.metadata, args.workers, args.thermal)
