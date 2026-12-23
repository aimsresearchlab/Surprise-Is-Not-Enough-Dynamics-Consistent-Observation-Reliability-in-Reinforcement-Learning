import os, pickle, sys, json
import numpy as np, pandas as pd, torch
from dcr.detectors.twosided import TwoSidedStat
from dcr.eval.metrics import summarize, auroc

torch.set_num_threads(2)
for res_dir in sys.argv[1:]:
    M = pickle.load(open(os.path.join(res_dir, "models.pkl"), "rb")); rolls = pickle.load(open(os.path.join(res_dir, "rollouts.pkl"), "rb"))
    args = json.load(open(os.path.join(res_dir, "args.json"))); met = pd.read_csv(os.path.join(res_dir, "metrics.csv"))
    full, masked = M["full"], M["masked"]
    dets = [TwoSidedStat(full, masked, mode="perstep", source="full", name="twosided_perstep"),
            TwoSidedStat(full, masked, windows=(32,), mode="window", source="full", name="twosided_W32"),
            TwoSidedStat(full, masked, mode="multiscale", source="full", name="dcr_multiscale"),
            TwoSidedStat(full, masked, mode="multiscale", source="masked", name="dcr_multiscale_masked"),
            TwoSidedStat(full, masked, mode="multiscale", source="both", name="dcr_multiscale_both")]
    met = met[~met.detector.isin([d.name for d in dets])]
    cache = {d.name: {fam: [d.score(r["obs"], r["act"]) for r in rs] for fam, rs in rolls.items()} for d in dets}
    rows = []
    for d in dets:
        for fam in [f for f in rolls if f != "clean"]:
            recs, ch = [], []
            for r, (s, c) in list(zip(rolls["clean"], cache[d.name]["clean"])) + list(zip(rolls[fam], cache[d.name][fam])):
                recs.append({"y": r["mask"].any(1), "s": s, "onset": r["onset"]})
                if r["onset"] is not None: ch.append(auroc(r["mask"].reshape(-1), c.reshape(-1)))
            m = summarize(recs); m["chan_auroc"] = float(np.nanmean(ch))
            rows.append({"env": args["env_id"], "seed": args["seed"], "ckpt": args["ckpt"], "detector": d.name, "family": fam, **m})
    met = pd.concat([met, pd.DataFrame(rows)], ignore_index=True); met.to_csv(os.path.join(res_dir, "metrics.csv"), index=False)
    sc = pickle.load(open(os.path.join(res_dir, "scores.pkl"), "rb"))
    for d in dets:
        for fam in [f for f in rolls if f != "clean"]:
            sc["raw"][(d.name, fam)] = [s for s, _ in cache[d.name]["clean"]] + [s for s, _ in cache[d.name][fam]]
    pickle.dump(sc, open(os.path.join(res_dir, "scores.pkl"), "wb"))
    piv = met[met.detector.isin([d.name for d in dets] + ["two_sided_innovation_W32", "dcr_lofo", "pedm_nll"])].pivot(index="detector", columns="family", values="auroc").round(3)
    piv["mean"] = piv.mean(1).round(3); print(res_dir); print(piv.to_string(), flush=True)
