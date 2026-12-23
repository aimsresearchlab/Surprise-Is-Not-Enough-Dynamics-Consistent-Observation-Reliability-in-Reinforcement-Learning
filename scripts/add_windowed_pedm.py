import os, pickle, sys, json, glob
import numpy as np, pandas as pd
from dcr.detectors.base import rolling_sums
from dcr.eval.metrics import summarize
W = 32
for rd in sys.argv[1:] or sorted(glob.glob("results/raw/*__ckpt*")):
    sp = os.path.join(rd, "scores.pkl"); mp = os.path.join(rd, "metrics.csv")
    if not (os.path.exists(sp) and os.path.exists(mp)): continue
    sc = pickle.load(open(sp, "rb")); rolls = pickle.load(open(os.path.join(rd, "rollouts.pkl"), "rb")); args = json.load(open(os.path.join(rd, "args.json")))
    met = pd.read_csv(mp); met = met[met.detector != f"pedm_nll_W{W}"]
    n_clean = len(rolls["clean"]); rows = []
    for fam in [f for f in rolls if f != "clean"]:
        raw = sc["raw"].get(("pedm_nll", fam))
        if raw is None: continue
        def win(s):
            S, _, n = rolling_sums(np.asarray(s, np.float64)[:, None], W); return (S / n)[:, 0]
        recs = [{"y": r["mask"].any(1), "s": win(s), "onset": r["onset"]} for r, s in zip(rolls["clean"] + rolls[fam], raw)]
        m = summarize(recs); m["chan_auroc"] = float("nan")
        rows.append({"env": args["env_id"], "seed": args["seed"], "ckpt": args["ckpt"], "detector": f"pedm_nll_W{W}", "family": fam, **m})
        sc["raw"][(f"pedm_nll_W{W}", fam)] = [r["s"] for r in recs]
    pd.concat([met, pd.DataFrame(rows)], ignore_index=True).to_csv(mp, index=False); pickle.dump(sc, open(sp, "wb"))
print("windowed PEDM added")
