import glob, os, pickle, sys, re
import numpy as np, pandas as pd
from dcr.detectors.twosided import TwoSidedStat
from dcr.eval.metrics import auroc
rows = []
for rd in sorted(glob.glob("results/raw/Ant-v5__sac__s*__ckpt*")):
    if not os.path.exists(rd + "/models.pkl"): continue
    M = pickle.load(open(rd + "/models.pkl", "rb")); rolls = pickle.load(open(rd + "/rollouts.pkl", "rb"))
    stat = TwoSidedStat(M["full"], None, mode="multiscale", source="full")
    clean = [stat.score(r["obs"], r["act"])[0] for r in rolls["clean"]]
    m = re.search(r"__s(\d+)__ckpt(\d+)", rd); seed, ckpt = int(m.group(1)), int(m.group(2))
    for fam in [f for f in rolls if f != "clean"]:
        sc = {id(r): stat.score(r["obs"], r["act"])[0] for r in rolls[fam]}
        for grp, sel in [("kinematic", lambda c: c < 27), ("contact", lambda c: c >= 27)]:
            rs = [r for r in rolls[fam] if sel(r["channels"][0])]
            if not rs: continue
            ys = np.concatenate([np.zeros(len(c), bool) for c in clean] + [r["mask"].any(1) for r in rs])
            ss = np.concatenate(clean + [sc[id(r)] for r in rs])
            rows.append({"seed": seed, "ckpt": ckpt, "family": fam, "group": grp, "n": len(rs), "auroc": auroc(ys, ss)})
if not rows: sys.exit("no Ant results yet")
df = pd.DataFrame(rows); df.to_csv("results/ant_split.csv", index=False)
print(df.groupby(["ckpt", "family", "group"]).auroc.mean().unstack().round(3))
