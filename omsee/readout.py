"""Cached block features, the additive linear readout, and source-only exit selection.

An exit configuration is a triplet (RGB, depth, IR) of 1-based encoder blocks.
"""

import itertools
import json
import os
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = Path(os.environ.get("OMSEE_CACHE", ROOT / "cache"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DS = ("C", "P", "S", "W")          # CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA
MODALITIES = ("rgb", "depth", "ir")
DEPTH, WIDTH = 12, 768
LAMBDA = 1e-3
CONFIGS = list(itertools.product(range(1, DEPTH + 1), repeat=3))
DIRECTIONS = {"CW_to_PS": (("C", "W"), ("P", "S")), "PS_to_CW": (("P", "S"), ("C", "W"))}
MISSING = {"D": ("depth",), "I": ("ir",), "DI": ("depth", "ir")}


def gflops(config):
    """Encoder cost of one RGB, depth, and IR triplet, counting multiplications and additions separately."""
    return 0.693633024 + 2.90790912 * sum(config)


# ------------------------------------------------------------------ features
def load_split(domain, split, encoder="clip"):
    """Block averages [N, 3, 12, 768] in half precision, and labels (1 bona fide, 0 attack)."""
    with np.load(CACHE / encoder / f"{domain}_{split}.npz") as z:
        return torch.from_numpy(z["feats"]).to(DEVICE), z["y"]


def features(x, config):
    """Concatenate the block chosen for each modality, [N, 2304]."""
    return torch.cat([x[:, m, depth - 1].float() for m, depth in enumerate(config)], 1)


def join(data, domains, config):
    x = torch.cat([features(data[d][0], config) for d in domains])
    return x, torch.from_numpy(np.concatenate([data[d][1] for d in domains])).to(DEVICE)


# ------------------------------------------------------------------- readout
def fit(x, y, missing=None):
    """Class-balanced, L2-regularized logistic regression fitted with full-batch L-BFGS.

    missing: optional [N, 3] bool tensor for Protocol 2+. Statistics then use the available inputs only, and the
    standardized features of a missing input are set to zero.
    Returns (mean, scale, weights) with the bias in weights[0].
    """
    if missing is None:
        mean, scale = x.mean(0), x.std(0) + 1e-6
    else:
        parts = x.view(len(x), 3, WIDTH)
        available = [parts[~missing[:, m], m] for m in range(3)]
        mean = torch.cat([a.mean(0) for a in available])
        scale = torch.cat([a.std(0) + 1e-6 for a in available])
    x = (x - mean) / scale
    if missing is not None:
        x = (x.view(len(x), 3, WIDTH) * (~missing)[..., None]).flatten(1)
    w = torch.zeros(x.shape[1] + 1, device=x.device, requires_grad=True)
    balance = torch.where(y == 1, 0.5 / (y == 1).float().mean(), 0.5 / (y == 0).float().mean())
    optimizer = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w[1:] + w[0], y.float(), weight=balance)
        loss = loss + LAMBDA * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return mean, scale, w.detach()


def score(head, x, drop=()):
    """Bona fide logits. A modality in `drop` is unavailable, so its standardized features are zero."""
    mean, scale, w = head
    z = (x - mean) / scale
    if drop:
        z = z.view(len(z), 3, WIDTH).clone()
        for m in drop:
            z[:, MODALITIES.index(m)] = 0
        z = z.flatten(1)
    return (z @ w[1:] + w[0]).cpu().numpy()


# ----------------------------------------------------------------- selection
def source_error(data, sources, config):
    """HTER on each source dataset after fitting on the remaining sources."""
    x = {d: features(data[d][0], config) for d in sources}
    errors = {}
    for held in sources:
        rest = [d for d in sources if d != held]
        y = torch.from_numpy(np.concatenate([data[d][1] for d in rest])).to(DEVICE)
        errors[held] = evaluate(score(fit(torch.cat([x[d] for d in rest]), y), x[held]), data[held][1])["HTER"]
    return errors


def fold_path(split, encoder="clip"):
    return RESULTS / "source_folds" / encoder / f"{split}.jsonl"


def read_folds(split, encoder="clip", limit=None):
    """{config: {held-out source: HTER}} for a Protocol 1 target or a Protocol 3 direction."""
    rows = {tuple(r["config"]): r["folds"]
            for r in map(json.loads, fold_path(split, encoder).read_text(encoding="utf-8").splitlines())}
    expected = {c for c in CONFIGS if limit is None or sum(c) <= limit}
    if not expected <= set(rows):
        raise ValueError(f"{len(expected - set(rows))} configurations of {split} have not been scored")
    return rows


def objective(folds):
    return {config: fmean(errors.values()) for config, errors in folds.items()}


def select(errors, accept=lambda config: True):
    """Lowest mean source error. Ties are broken lexicographically."""
    return min((c for c in errors if accept(c)), key=lambda c: (errors[c], c))


def is_common(config):
    return config[0] == config[1] == config[2]


def is_shared_auxiliary(config):
    return config[1] == config[2]


def training_masks(data, seed):
    """Protocol 2+: depth and IR are each missing from a training sample with probability 0.7."""
    generator = torch.Generator().manual_seed(seed)
    return {d: torch.cat([torch.zeros(len(data[d][1]), 1, dtype=torch.bool),
                          torch.rand(len(data[d][1]), 2, generator=generator) < 0.7], 1).to(DEVICE) for d in DS}


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
