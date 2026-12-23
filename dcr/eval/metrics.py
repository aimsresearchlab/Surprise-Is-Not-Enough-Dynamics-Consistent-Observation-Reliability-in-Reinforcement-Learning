from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def auroc(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=1e9, neginf=-1e9)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(y, s):
    y = np.asarray(y).astype(int); s = np.nan_to_num(np.asarray(s, dtype=np.float64), nan=0.0, posinf=1e9, neginf=-1e9)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def threshold_at_far(clean_scores, far=0.05):
    return float(np.quantile(np.nan_to_num(clean_scores, nan=0.0), 1 - far))


def far_at_tpr(y, s, tpr=0.95):
    y = np.asarray(y).astype(bool); s = np.nan_to_num(np.asarray(s, dtype=np.float64))
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    thr = np.quantile(s[y], 1 - tpr)
    return float((s[~y] >= thr).mean())


def detection_delay(step_scores, onset, thr):
    s = np.nan_to_num(np.asarray(step_scores))
    post = s[onset:]
    hits = np.where(post > thr)[0]
    if len(hits) == 0:
        return len(post), False
    return int(hits[0]), True


def summarize(records, far=0.05):
    ys = np.concatenate([r["y"] for r in records]); ss = np.concatenate([r["s"] for r in records])
    clean_steps = np.concatenate([r["s"][~r["y"].astype(bool)] for r in records])
    thr = threshold_at_far(clean_steps, far)
    delays, dets = [], []
    for r in records:
        if r.get("onset") is not None:
            d, ok = detection_delay(r["s"], r["onset"], thr); delays.append(d); dets.append(ok)
    out = {"auroc": auroc(ys, ss), "auprc": auprc(ys, ss), "far_at_95tpr": far_at_tpr(ys, ss, 0.95),
           "n_steps": int(len(ys)), "pos_rate": float(ys.mean())}
    if delays:
        out.update({"median_delay": float(np.median(delays)), "detect_rate": float(np.mean(dets)),
                    "mean_delay_detected": float(np.mean([d for d, ok in zip(delays, dets) if ok])) if any(dets) else float("nan")})
    return out
