"""HTER and AUC on a test split. As in SSDG and MMDG, HTER is computed at the equal error rate point."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def evaluate(scores, labels):
    """scores: bona fide logits; labels: 1 real / 0 spoof."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    pred = scores >= thr[i]
    far = np.mean(pred[labels == 0]) if np.any(labels == 0) else 0.0      # spoof accepted as real (APCER)
    frr = np.mean(~pred[labels == 1]) if np.any(labels == 1) else 0.0     # real rejected (BPCER)
    hter = (far + frr) / 2
    return {"HTER": 100 * float(hter), "AUC": 100 * float(auc)}
