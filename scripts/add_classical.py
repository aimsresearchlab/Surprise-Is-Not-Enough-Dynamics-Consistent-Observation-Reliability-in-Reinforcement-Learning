import os, pickle, sys, json, glob
import numpy as np, pandas as pd
from dcr.detectors.base import rolling_sums
from dcr.detectors.twosided import TwoSidedStat
from dcr.eval.metrics import summarize, auroc, threshold_at_far, detection_delay
K, H, W = 0.5, 5.0, 32
FARS = {"far01": 0.01, "far001": 0.001}

def cusum(z, t0):
    T, D = z.shape; sp = np.zeros(D); sm = np.zeros(D); c = np.zeros((T, D), np.float32)
    for t in range(t0, T):
        sp = np.maximum(0.0, sp + z[t] - K); sm = np.maximum(0.0, sm - z[t] - K)
        c[t] = np.maximum(sp, sm); sp = np.where(sp > H, 0.0, sp); sm = np.where(sm > H, 0.0, sm)
    return c

def nis(z, t0):
    S, S2, n = rolling_sums(z, W); c = np.abs((S2 - n) / np.sqrt(2 * n)); c[:t0] = 0; return c.astype(np.float32)

dirs = sys.argv[1:] or sorted(glob.glob("results/raw/*__ckpt*"))
for rd in dirs:
    sp_, mp = os.path.join(rd, "scores.pkl"), os.path.join(rd, "metrics.csv")
    if not (os.path.exists(sp_) and os.path.exists(mp) and os.path.exists(os.path.join(rd, "models.pkl"))): continue
    mo = pickle.load(open(os.path.join(rd, "models.pkl"), "rb")); rolls = pickle.load(open(os.path.join(rd, "rollouts.pkl"), "rb"))
    sc = pickle.load(open(sp_, "rb")); args = json.load(open(os.path.join(rd, "args.json")))
    met = pd.read_csv(mp); met = met[~met.detector.isin(["cusum_k05", f"nis_W{W}"])]
    ts = TwoSidedStat(mo["full"]); n_clean = len(rolls["clean"]); rows = []
    zs = {fam: [ts._z(r["obs"], r["act"], "full") for r in rs] for fam, rs in rolls.items()}
    for det, fn in [("cusum_k05", cusum), (f"nis_W{W}", nis)]:
        for fam in [f for f in rolls if f != "clean"]:
            recs, chan = [], []
            for r, (z, t0) in zip(rolls["clean"] + rolls[fam], zs["clean"] + zs[fam]):
                c = fn(z, t0); recs.append({"y": r["mask"].any(1), "s": c.max(1), "onset": r["onset"]})
                if r["onset"] is not None: chan.append(auroc(r["mask"].reshape(-1), c.reshape(-1)))
            m = summarize(recs); m["chan_auroc"] = float(np.nanmean(chan)) if chan else float("nan")
            clean = np.concatenate([x["s"] for x in recs[:n_clean]])
            for tag, far in FARS.items():
                thr = threshold_at_far(clean, far); ds, ok = zip(*[detection_delay(x["s"], x["onset"], thr) for x in recs[n_clean:]])
                m[f"median_delay_{tag}"] = float(np.median(ds)); m[f"detect_rate_{tag}"] = float(np.mean(ok))
                m[f"mean_delay_det_{tag}"] = float(np.mean([d for d, h in zip(ds, ok) if h])) if any(ok) else float("nan")
            rows.append({"env": args["env_id"], "seed": args["seed"], "ckpt": args["ckpt"], "detector": det, "family": fam, **m})
            sc["raw"][(det, fam)] = [x["s"] for x in recs]
    pd.concat([met, pd.DataFrame(rows)], ignore_index=True).to_csv(mp, index=False); pickle.dump(sc, open(sp_, "wb"))
    print("done", rd, flush=True)
print("classical baselines added")
