"""MMDG benchmark data: C (CASIA-CeFA), P (PADISI-Face), S (CASIA-SURF), W (WMCA).

Protocol list format (official MMDG-Benchmark/*.txt):
    C/S/W:  <rgb_path> <depth_path> <ir_path> <label>      label 1 = real, 0 = spoof
    P    :  <file.npz>\t<label>

Local folder layouts rarely match the official relative paths, so every dataset is configured in a JSON file
(configs/paths.json) with a `root` and an optional list of regex `remap` rules applied to each relative path.

WMCA can be read straight from the official preprocessed HDF5 release (`"format": "wmca_hdf5"`): each list path
WMCA-Image/R_CDIT/<video>/<modality>/NNNN.jpg maps to frame NNNN of <video>.hdf5, colour taken from
preprocessed-face-station_RGB (3x128x128) and depth / infrared from channels 1 / 2 of preprocessed-face-station_CDIT
(4x128x128 = grey, depth, infrared, thermal).  Frames not stored in a video (only 2 short videos, flagged in the
official protocol README) are replaced by the nearest stored frame.

PADISI-Face (`"format": "padisi_npz"`) comes as padisi_USC_FACE_MULTI_SPECTRAL_preprocessed/ID_<subject>_<code>_<cond>.npz,
each holding key "data" of shape (1, 22, 320, 256), float32 in [0, 1].  The list name <code>.npz is the 8-character
code in the file name.  Channels (identified by eye): 0-2 colour in BGR order, 3 NIR (RealSense), 4 depth (near = dark,
low contrast), 5 thermal, 6-21 further NIR/SWIR bands.  `channels` in the config picks rgb/depth/ir (default
[2,1,0] / [4] / [3]); `depth_norm: "stretch"` optionally min-max stretches depth over valid pixels and inverts it so
that near = bright as in C/S/W (off by default: the benchmark authors' choice is not documented).
"""
import glob
import json
import os
import re

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

MODALITIES = ("rgb", "depth", "ir")

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DATASET_NAMES = {"C": "CASIA-CeFA", "P": "PADISI-Face", "S": "CASIA-SURF", "W": "WMCA"}


def load_paths_config(path):
    with open(path) as f:
        return json.load(f)


def read_list(list_file):
    rows = []
    with open(list_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rows.append((parts[:-1], int(parts[-1])))
    return rows


class MultiModalFAS(Dataset):
    """One dataset and split.  Returns (dict modality -> tensor, label)."""

    def __init__(self, name, split, cfg, bench_dir, img_size=224):
        self.name = name
        dcfg = cfg[name]
        self.root = dcfg["root"]
        self.remap = [(re.compile(p), r) for p, r in dcfg.get("remap", [])]
        self.npz_keys = dcfg.get("npz_keys", {"rgb": "color", "depth": "depth", "ir": "ir"})
        self.format = dcfg.get("format", "images")
        if self.format == "wmca_hdf5":
            index = lambda root: {os.path.basename(f)[:-5]: f for f in glob.glob(os.path.join(root, "*", "*.hdf5"))}
            self.h5_cdit, self.h5_rgb = index(dcfg["cdit_root"]), index(dcfg["rgb_root"])
        if self.format == "padisi_npz":
            self.channels = dcfg.get("channels", {"rgb": [2, 1, 0], "depth": [4], "ir": [3]})
            self.depth_norm = dcfg.get("depth_norm", "raw")
            self.npz_index = {}
            for f in glob.glob(os.path.join(self.root, "**", "*.npz"), recursive=True):
                m = re.match(r"ID_[0-9a-f]+_([0-9a-z]{8})_", os.path.basename(f))
                if m:
                    self.npz_index[m.group(1) + ".npz"] = f
        self.rows = read_list(os.path.join(bench_dir, f"{name}-{split}.txt"))
        if dcfg.get("skip_bad_files", False):  # drop rows with a missing or 0-byte file (deviates from the benchmark!)
            ok = lambda f: os.path.isfile(f) and os.path.getsize(f) > 0
            n = len(self.rows)
            self.rows = [r for r in self.rows if all(ok(self.resolve(p)) for p in r[0])]
            if len(self.rows) < n:
                print(f"[{name}-{split}] skipped {n - len(self.rows)}/{n} rows with missing/empty files")
        self.tf = T.Compose([T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
                             T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    def resolve(self, rel):
        if self.format == "padisi_npz":
            return self.npz_index.get(rel, os.path.join(self.root, rel))
        for pat, rep in self.remap:
            rel = pat.sub(rep, rel)
        return os.path.join(self.root, rel)

    def __len__(self):
        return len(self.rows)

    def _load_wmca(self, path):
        import h5py
        parts = path.split("/")
        video, frame = parts[-3], int(os.path.splitext(parts[-1])[0])
        def read(path):
            with h5py.File(path, "r") as f:
                if f"Frame_{frame}" not in f:  # short videos: nearest stored frame (frame numbers can be sparse)
                    nums = [int(k.split("_")[1]) for k in f.keys() if k.startswith("Frame_")]
                    return f[f"Frame_{min(nums, key=lambda n: (abs(n - frame), -n))}/array"][()]
                return f[f"Frame_{frame}/array"][()]
        rgb = read(self.h5_rgb[video]).transpose(1, 2, 0)
        cdit = read(self.h5_cdit[video])
        return [Image.fromarray(rgb), Image.fromarray(cdit[1]).convert("RGB"), Image.fromarray(cdit[2]).convert("RGB")]

    def _load_padisi(self, rel):
        data = np.load(self.resolve(rel), allow_pickle=False)["data"][0]  # (22, H, W) in [0, 1]
        imgs = []
        for m in MODALITIES:
            arr = data[self.channels[m]].astype(np.float32)
            if m == "depth" and self.depth_norm == "stretch":
                valid = arr > 0
                if valid.any():
                    lo, hi = np.percentile(arr[valid], [2, 98])
                    arr = np.where(valid, 1 - np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1), 0)
            arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
            imgs.append(Image.fromarray(arr if arr.shape[-1] == 3 else arr[..., 0]).convert("RGB"))
        return imgs

    def _load_images(self, paths):
        if self.format == "wmca_hdf5":
            return self._load_wmca(paths[0])
        if self.format == "padisi_npz":
            return self._load_padisi(paths[0])
        if len(paths) == 3:
            return [Image.open(self.resolve(p)).convert("RGB") for p in paths]
        # PADISI: one npz holding all modalities.
        data = np.load(self.resolve(paths[0]))
        imgs = []
        for m in MODALITIES:
            arr = data[self.npz_keys[m]]
            if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                arr = arr.transpose(1, 2, 0)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.float32)
                arr = (255 * (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)).astype(np.uint8)
            imgs.append(Image.fromarray(arr.squeeze()).convert("RGB"))
        return imgs

    def __getitem__(self, i):
        paths, label = self.rows[i]
        imgs = self._load_images(paths)
        return {m: self.tf(im) for m, im in zip(MODALITIES, imgs)}, label
