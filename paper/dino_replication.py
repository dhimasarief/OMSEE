"""Extract DINO block features and repeat the fixed-budget allocation study."""

import argparse
import itertools
import json
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from budget_ablation import B, DS, EXPERIMENTS, FAMILIES, PAPER, evaluate

ROOT = EXPERIMENTS
sys.path.insert(0, str(ROOT))
from lsts.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(768, 2304)
        self.attn.proj = nn.Linear(768, 768)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(768, 3072)
        self.mlp.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        n, length, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(n, length, 3, 12, 64).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v)
        x = x + self.attn.proj(attention.transpose(1, 2).reshape(n, length, 768))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class DinoViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 768, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, x):
        patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(len(x), -1, -1), patches], dim=1) + self.pos_embed
        means = []
        for block in self.blocks:
            tokens = block(tokens)
            means.append(tokens[:, 1:].mean(1))
        return torch.stack(means, dim=1)


@torch.inference_mode()
def extract(cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    model = DinoViT()
    model.load_state_dict(torch.load(ROOT / "weights/dino_vitbase16_pretrain.pth", weights_only=True))
    model = model.to(B.dev).eval()
    config = load_paths_config(ROOT / "configs/paths.json")
    def stats(values):
        return torch.tensor(values, device=B.dev).reshape(1, 3, 1, 1)
    clip_std, clip_mean = stats(CLIP_STD), stats(CLIP_MEAN)
    dino_mean, dino_std = stats((0.485, 0.456, 0.406)), stats((0.229, 0.224, 0.225))
    for split in ("train", "test"):
        for domain in DS:
            path = cache / f"{domain}_{split}.npz"
            if path.exists():
                continue
            ds = MultiModalFAS(domain, split, config, ROOT / "MMDG-Benchmark")
            features, outcomes = [], []
            for images, labels, _ in DataLoader(ds, batch_size=48, num_workers=workers, pin_memory=True):
                x = torch.stack([images[m] for m in ("rgb", "depth", "ir")], dim=1).flatten(0, 1).to(B.dev)
                x = (x * clip_std + clip_mean - dino_mean) / dino_std
                with torch.autocast(device_type=B.dev, enabled=B.dev == "cuda"):
                    z = model(x)
                features.append(z.reshape(len(labels), 3, 12, 768).half().cpu().numpy())
                outcomes.append(labels.numpy())
            with path.with_suffix(".partial").open("wb") as output:
                np.savez(output, feats=np.concatenate(features), y=np.concatenate(outcomes))
            path.with_suffix(".partial").replace(path)
            print("Extracted", domain, split, len(ds), flush=True)


def load(cache, domain, split):
    with np.load(cache / f"{domain}_{split}.npz") as z:
        y = z["y"]
        with np.load(Path(B.CACHE) / f"{domain}_{split}.npz") as clip:
            assert np.array_equal(clip["y"], y)
        return torch.from_numpy(z["feats"]).to(B.dev), y


def run(cache, caps, shard=None, merge=False):
    train = {d: load(cache, d, "train") for d in DS}
    state_path = cache / "folds.jsonl"
    rows = {}
    configs = [c for c in itertools.product(range(1, 13), repeat=3) if sum(c) <= max(caps)]
    if shard is not None:
        start, stop = shard
        selection_configs = configs[start:stop]
        state_path = cache / f"folds_{start}_{stop}.jsonl"
    else:
        selection_configs = configs
    state_files = sorted(cache.glob("folds*.jsonl")) if merge else [state_path]
    for path in state_files:
        if path.exists():
            rows.update({tuple(row["config"]): row["folds"]
                         for row in map(json.loads, path.read_text().splitlines())})
    if merge:
        missing = set(configs) - rows.keys()
        if missing:
            raise ValueError(f"Missing scores for {len(missing)} configurations")
        selection_configs = []
    pairs = list(itertools.combinations(DS, 2))
    labels = {s: torch.from_numpy(np.concatenate([train[d][1] for d in s])).to(B.dev) for s in pairs}
    with state_path.open("a", encoding="utf-8") as state:
        for c in selection_configs:
            if c in rows:
                continue
            features = {d: B.feat(train[d][0], c) for d in DS}
            fold = {}
            for pair in pairs:
                a, b = [d for d in DS if d not in pair]
                x = torch.cat([features[d] for d in pair])
                logits = B.probe(x, labels[pair], torch.cat([features[a], features[b]]))
                cut = len(train[a][1])
                fold[b + a] = evaluate(logits[:cut], train[a][1])["HTER"]
                fold[a + b] = evaluate(logits[cut:], train[b][1])["HTER"]
            rows[c] = fold
            state.write(json.dumps({"config": c, "folds": fold}) + "\n")
            state.flush()
            if len(rows) % 10 == 0:
                print("Scored", len(rows), "configurations", flush=True)
    if shard is not None:
        return
    report = {cap: {} for cap in caps}
    for target in DS:
        sources = [d for d in DS if d != target]
        xtest, ytest = load(cache, target, "test")
        yfit = torch.from_numpy(np.concatenate([train[d][1] for d in sources])).to(B.dev)
        final_scores = {}
        for cap in caps:
            report[cap][target] = {}
            for family, accepts in FAMILIES.items():
                candidates = [c for c in configs if sum(c) <= cap and accepts(c)]
                source_hter, c = min((fmean(rows[c][target + d] for d in sources), c) for c in candidates)
                if c not in final_scores:
                    xfit = torch.cat([B.feat(train[d][0], c) for d in sources])
                    final_scores[c] = evaluate(B.probe(xfit, yfit, B.feat(xtest, c)), ytest)
                result = final_scores[c]
                report[cap][target][family] = {"blocks": c, "candidates": len(candidates),
                    "source_HTER": source_hter, "HTER": result["HTER"], "AUC": result["AUC"],
                    "GFLOPs": 0.693633024 + 2.90790912 * sum(c)}
    (PAPER / "dino_allocation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(B.CACHE) / "dino")
    parser.add_argument("--caps", type=int, nargs="+", default=[9, 11])
    parser.add_argument("--workers", type=int, default=4)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--shard", type=int, nargs=2, metavar=("START", "STOP"))
    stages.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.shard is None and not args.merge:
        extract(args.cache, args.workers)
    run(args.cache, args.caps, args.shard, args.merge)
