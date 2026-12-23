import os, pickle, sys, json
import numpy as np, pandas as pd
from dcr.eval.metrics import threshold_at_far, detection_delay
FARS = {"far01": 0.01, "far001": 0.001}
for rd in sys.argv[1:]:
    sc = pickle.load(open(os.path.join(rd, "scores.pkl"), "rb")); rolls = pickle.load(open(os.path.join(rd, "rollouts.pkl"), "rb"))
    met = pd.read_csv(os.path.join(rd, "metrics.csv")); n_clean = len(rolls["clean"])
    cols = {}
    for (det, fam), scores in sc["raw"].items():
        clean = np.concatenate(scores[:n_clean]); 
        for tag, far in FARS.items():
            thr = threshold_at_far(clean, far); ds, ok = [], []
            for r, s in zip(rolls[fam], scores[n_clean:]):
                d, hit = detection_delay(s, r["onset"], thr); ds.append(d); ok.append(hit)
            cols[(det, fam, f"median_delay_{tag}")] = float(np.median(ds)); cols[(det, fam, f"detect_rate_{tag}")] = float(np.mean(ok))
            cols[(det, fam, f"mean_delay_det_{tag}")] = float(np.mean([d for d, h in zip(ds, ok) if h])) if any(ok) else float("nan")
    for (det, fam, col), v in cols.items():
        met.loc[(met.detector == det) & (met.family == fam), col] = v
    met.to_csv(os.path.join(rd, "metrics.csv"), index=False); print("updated", rd)
