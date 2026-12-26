"""Subject identities of the benchmark rows, and HTER under subject resampling."""

import os
import re

import numpy as np

from .data import read_list
from .readout import ROOT


def subject_ids(domain, split, labels, paths):
    """Subject of every row of an official split list, in list order."""
    rows = read_list(ROOT / "MMDG-Benchmark" / f"{domain}-{split}.txt")
    assert np.array_equal(labels, [label for _, label in rows])
    names = [r[0] for r, _ in rows]
    if domain == "C":
        return ["/".join(n.split("/")[2:4]) for n in names]
    if domain == "S":
        return [next(p for p in n.split("/") if re.fullmatch(r"[A-Z]{4}_[A-Z]{2}\d{4}", p)) for n in names]
    if domain == "W":
        return [n.split("/")[2].split("_")[0] for n in names]
    subject = {}
    for file in os.listdir(paths["P"]["root"]):
        match = re.match(r"ID_([0-9a-f]+)_([0-9a-z]{8})_", file)
        if match:
            subject[match.group(2) + ".npz"] = match.group(1)
    return [subject[n] for n in names]


def resampled_hter(scores, labels, weights):
    """HTER for each row of integer sample weights, with the same ROC points as metrics.evaluate."""
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    result = []
    for first in range(0, len(weights), 64):
        batch = weights[first:first + 64, order]
        positives = np.add.reduceat(batch * labels, starts, axis=1)
        totals = np.add.reduceat(batch, starts, axis=1)
        for positive, total in zip(positives, totals):
            present = total > 0
            tp = positive[present].cumsum()
            fp = (total[present] - positive[present]).cumsum()
            keep = np.r_[True, (np.diff(tp, n=2) != 0) | (np.diff(fp, n=2) != 0), True] if len(tp) > 2 else slice(None)
            far = np.r_[0, fp[keep] / fp[-1]]
            tpr = np.r_[0, tp[keep] / tp[-1]]
            i = np.argmin(np.abs(1 - tpr - far))
            result.append(50 * (far[i] + (1 - tpr[i])))
    return np.asarray(result)
