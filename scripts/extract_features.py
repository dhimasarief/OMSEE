"""Cache the average patch token after each of the 12 blocks, for every modality, dataset, and split.

python scripts/extract_features.py --encoder clip
python scripts/extract_features.py --encoder dino     # needs weights/dino_vitbase16_pretrain.pth
"""

import argparse

import _path  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader

from omsee.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from omsee.encoder import DinoViT, clip_block_means, load_clip
from omsee.readout import CACHE, DEVICE, DS, MODALITIES, ROOT


def build(name):
    if name == "clip":
        visual = load_clip(DEVICE)
        return lambda x: clip_block_means(visual, x)
    model = DinoViT()
    model.load_state_dict(torch.load(ROOT / "weights" / "dino_vitbase16_pretrain.pth", weights_only=True))
    model = model.to(DEVICE).eval()

    def constant(values):
        return torch.tensor(values, device=DEVICE).view(1, 3, 1, 1)

    clip_mean, clip_std = constant(CLIP_MEAN), constant(CLIP_STD)
    mean, std = constant((0.485, 0.456, 0.406)), constant((0.229, 0.224, 0.225))

    def encode(x):  # the loader returns CLIP-normalized images
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            return model((x * clip_std + clip_mean - mean) / std)

    return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("clip", "dino"), default="clip")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = load_paths_config(ROOT / "configs" / "paths.json")
    folder = CACHE / args.encoder
    folder.mkdir(parents=True, exist_ok=True)
    encode = build(args.encoder)
    for domain in DS:
        for split in ("train", "test"):
            path = folder / f"{domain}_{split}.npz"
            if path.exists():
                continue
            dataset = MultiModalFAS(domain, split, config, ROOT / "MMDG-Benchmark")
            feats, labels = [], []
            for images, y in DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, pin_memory=True):
                x = torch.stack([images[m] for m in MODALITIES], 1).flatten(0, 1).to(DEVICE)
                feats.append(encode(x).reshape(len(y), 3, 12, 768).half().cpu().numpy())
                labels.append(y.numpy())
            partial = path.with_suffix(".partial")
            with partial.open("wb") as file:
                np.savez(file, feats=np.concatenate(feats), y=np.concatenate(labels))
            partial.replace(path)
            print(args.encoder, domain, split, len(dataset), flush=True)


if __name__ == "__main__":
    main()
