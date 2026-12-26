"""Exact patch contributions to the attack logit for one attack sample of each target (Fig. 2)."""

import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import torch

from omsee.data import MultiModalFAS, load_paths_config
from omsee.encoder import clip_patches, load_clip
from omsee.readout import (DEVICE, DS, MODALITIES, RESULTS, ROOT, features, fit, join, load_split, objective,
                           read_folds, select, write_json)


def main():
    paths = load_paths_config(ROOT / "configs" / "paths.json")
    chosen = {t: select(objective(read_folds(t))) for t in DS}
    train = {d: load_split(d, "train") for d in DS}
    visual = load_clip(DEVICE)
    rng = np.random.default_rng(0)
    records, maps = {}, {}
    for target in DS:
        exits = chosen[target]
        mean, scale, w = fit(*join(train, [d for d in DS if d != target], exits))
        x_test, labels = load_split(target, "test")
        dataset = MultiModalFAS(target, "test", paths, ROOT / "MMDG-Benchmark")
        assert np.array_equal(labels, [label for _, label in dataset.rows])
        row = int(rng.choice(np.flatnonzero(labels == 0)))
        images, _ = dataset[row]
        tokens = torch.stack([clip_patches(visual, images[m].to(DEVICE), d) for m, d in zip(MODALITIES, exits)])
        count, width = tokens.shape[1:]
        weights = (w[1:] / scale).view(3, 1, width)
        attack = -((tokens - mean.view(3, 1, width)) * weights).sum(-1) / count
        pooled = tokens.mean(1).flatten()
        logit = ((pooled - mean) / scale) @ w[1:] + w[0]
        torch.testing.assert_close(w[0] - attack.sum(), logit, atol=1e-4, rtol=1e-4)
        cached = features(x_test[row:row + 1], exits)[0]
        if float(torch.nn.functional.cosine_similarity(pooled, cached, dim=0)) < 0.999:
            raise ValueError(f"{target}: patch averages disagree with the cached features")
        maps[target] = attack.view(3, 14, 14).cpu().numpy()
        records[target] = {"zero_based_test_row": row, "bona_fide_logit": float(logit), "bias": float(w[0]),
                           "attack_contributions": attack.sum(1).tolist()}
        print(target, exits, records[target], flush=True)

    limit = max(abs(values).max() for values in maps.values())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    figure, axes = plt.subplots(3, 4, figsize=(7.25, 4.65), layout="constrained")
    names = {"C": "CASIA-CeFA", "P": "PADISI-Face", "S": "CASIA-SURF", "W": "WMCA"}
    for col, target in enumerate(DS):
        for m, name in enumerate(("RGB", "Depth", "IR")):
            axis = axes[m, col]
            result = records[target]
            heat = axis.imshow(maps[target][m], cmap="RdBu_r", norm=norm, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(f"Block {chosen[target][m]}, sum {result['attack_contributions'][m]:+.2f}", fontsize=9, labelpad=3)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if m == 0:
                axis.set_title(f"{names[target]}\n$g={result['bona_fide_logit']:+.2f}$", fontsize=10)
            if col == 0:
                axis.set_ylabel(name, fontsize=10)
    bar = figure.colorbar(heat, ax=axes, shrink=0.78, pad=0.02)
    bar.set_label("Patch contribution to attack logit")
    figure.savefig(RESULTS / "fig_spoof_evidence.pdf")
    write_json(RESULTS / "spoof_evidence.json", {"blocks": chosen, "sampling_seed": 0, "targets": records})


if __name__ == "__main__":
    main()
