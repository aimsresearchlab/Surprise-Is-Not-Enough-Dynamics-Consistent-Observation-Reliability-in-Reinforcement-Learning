from __future__ import annotations
import os, pickle, re, sys
import numpy as np, pandas as pd
from scipy import stats

from dcr.detectors.base import rolling_sums
from dcr.detectors.twosided import TwoSidedStat
from dcr.eval.metrics import auroc, detection_delay, threshold_at_far

WINDOWS = (8, 32, 128)
FARS = (0.01, 0.001)
N_SPLITS = 20


def components(z, t0):
    out = []
    for W in WINDOWS:
        S, S2, n = rolling_sums(z.astype(np.float64), W)
        out += [S / np.sqrt(n), (S2 - n) / np.sqrt(2 * n)]
    c = np.stack(out, -1)
    c[:t0] = 0
    return c


def pedm_multiscale(ens, obs, act):
    _, c = ens.score(obs, act)
    return np.max([S / np.sqrt(n) for S, _, n in (rolling_sums(c.astype(np.float64), W) for W in WINDOWS)], axis=0)


def scorers(M):
    full, masked = M["full"], M["masked"]
    ens = next(b for b in M["baselines"] if b.name == "pedm_nll")
    two = TwoSidedStat(full, masked, mode="multiscale")
    one = TwoSidedStat(full, masked, mode="multiscale", sides="one")

    def pedm_w32(o, a):
        s, _ = ens.score(o, a)
        S, _, n = rolling_sums(np.asarray(s, np.float64)[:, None], 32)
        return (S / n)[:, 0], None

    def pedm_ms(o, a):
        c = pedm_multiscale(ens, o, a)
        return c.max(1), c

    return {"dcr_multiscale": two.score, "onesided_multiscale": one.score, "pedm_nll_W32": pedm_w32, "pedm_nll_multiscale": pedm_ms}


def calibration(full, clean):
    stat = TwoSidedStat(full)
    zs = [stat._z(r["obs"], r["act"], "full") for r in clean]
    rows = []
    for d in range(zs[0][0].shape[1]):
        per_ep = [z[t0:, d].astype(np.float64) for z, t0 in zs]
        x = np.concatenate(per_ep)
        num = sum((e[1:] * e[:-1]).sum() for e in per_ep)
        row = {"channel": d, "z_mean": x.mean(), "z_std": x.std(), "z_excess_kurtosis": stats.kurtosis(x),
               "z_lag1_autocorr": num / (x ** 2).sum()}
        for j, (W, s) in enumerate([(W, s) for W in WINDOWS for s in "mv"]):
            c = np.concatenate([components(z, t0)[t0 + W - 1:, d, j] for z, t0 in zs])
            row[f"{s}{W}_std"] = c.std()
            row[f"{s}{W}_exceed5pct"] = np.mean(np.abs(c) > 1.96)
        rows.append(row)
    return rows


def heldout_thresholds(scored, seed):
    rng = np.random.default_rng(seed)
    clean, rows = scored["clean"], []
    splits = [rng.permutation(len(clean)) for _ in range(N_SPLITS)]
    for far in FARS:
        for fam in [f for f in scored if f != "clean"]:
            realised, delay, hit, early = [], [], [], []
            for p in splits:
                h = len(p) // 2
                thr = threshold_at_far(np.concatenate([clean[i]["s"] for i in p[:h]]), far)
                realised.append(np.mean(np.concatenate([clean[i]["s"] for i in p[h:]]) > thr))
                dd = [detection_delay(r["s"], r["onset"], thr) for r in scored[fam]]
                delay.append(np.median([d for d, _ in dd])); hit.append(np.mean([ok for _, ok in dd]))
                early.append(np.mean([(r["s"][:r["onset"]] > thr).any() for r in scored[fam]]))
            rows.append({"family": fam, "nominal_far": far, "realised_far": np.mean(realised), "realised_far_max": np.max(realised),
                         "median_delay": np.mean(delay), "detect_rate": np.mean(hit), "alarm_before_onset": np.mean(early)})
    return rows


def recalibrated(M, rolls):
    stat = TwoSidedStat(M["full"])
    comp = lambda r: components(*stat._z(r["obs"], r["act"], "full"))
    h = len(rolls["clean"]) // 2
    ref = np.concatenate([comp(r) for r in rolls["clean"][:h]])
    med = np.median(ref, 0)
    scale = np.quantile(np.abs(ref - med), 0.99, axis=0) + 1e-6
    up = np.quantile(ref - med, 0.99, axis=0) + 1e-6
    scored = {"dcr_empirical": lambda r: (np.abs(comp(r) - med) / scale).max((1, 2)),
              "onesided_empirical": lambda r: ((comp(r) - med) / up)[..., 1::2].max((1, 2))}
    scored |= {n: (lambda r, f=f: f(r["obs"], r["act"])[0]) for n, f in scorers(M).items()}
    rows = []
    for name, f in scored.items():
        s = {fam: [f(r) for r in (rs[h:] if fam == "clean" else rs)] for fam, rs in rolls.items()}
        y_clean = [np.zeros(len(x), bool) for x in s["clean"]]
        for fam in [k for k in rolls if k != "clean"]:
            y = np.concatenate(y_clean + [r["mask"].any(1) for r in rolls[fam]])
            rows.append({"detector": name, "family": fam, "auroc": auroc(y, np.concatenate(s["clean"] + s[fam]))})
    return rows


def localization(rs, thr):
    steps, first = [], []
    for r in rs:
        post = r["c"][r["onset"]:]
        ok = np.isin(post.argmax(1), r["channels"])
        steps.append(ok.mean())
        alarms = np.where(post.max(1) > thr)[0]
        if len(alarms):
            first.append(ok[alarms[0]])
    D = rs[0]["c"].shape[1]
    return {"top1_all_steps": np.mean(steps), "top1_first_alarm": np.mean(first) if first else np.nan,
            "chance": np.mean([len(r["channels"]) for r in rs]) / D}


def evaluate(M, rolls, seed=0):
    res = {"ablation": [], "thresholds": [], "localization": []}
    for name, score in scorers(M).items():
        scored = {}
        for fam, rs in rolls.items():
            scored[fam] = []
            for r in rs:
                s, c = score(r["obs"], r["act"])
                scored[fam].append({"s": s, "c": c, "y": r["mask"].any(1), "onset": r["onset"], "channels": r["channels"]})
            if fam != "clean":
                scored[fam] = [r for r in scored[fam] if r["onset"] < len(r["s"])]
        thr = threshold_at_far(np.concatenate([r["s"] for r in scored["clean"]]), 0.001)
        for fam in [f for f in rolls if f != "clean"]:
            both = scored["clean"] + scored[fam]
            res["ablation"].append({"detector": name, "family": fam,
                                    "auroc": auroc(np.concatenate([r["y"] for r in both]), np.concatenate([r["s"] for r in both]))})
            if scored[fam][0]["c"] is not None:
                res["localization"].append({"detector": name, "family": fam, **localization(scored[fam], thr)})
        res["thresholds"] += [{"detector": name, **row} for row in heldout_thresholds(scored, seed)]
    return res


def main(dirs, out="results/supplementary"):
    tables = {"calibration": [], "ablation": [], "recalibrated": [], "thresholds": [], "localization": []}
    for rd in dirs:
        env, seed, ckpt = re.search(r"([^/]+)__sac__s(\d+)__ckpt(\d+)", rd).groups()
        with open(os.path.join(rd, "models.pkl"), "rb") as f: M = pickle.load(f)
        with open(os.path.join(rd, "rollouts.pkl"), "rb") as f: rolls = pickle.load(f)
        res = evaluate(M, rolls, int(seed)) | {"calibration": calibration(M["full"], rolls["clean"]), "recalibrated": recalibrated(M, rolls)}
        for k, rows in res.items():
            tables[k] += [{"env": env, "seed": int(seed), "ckpt": int(ckpt), **r} for r in rows]
        print("done", rd, flush=True)
    os.makedirs(out, exist_ok=True)
    for k, rows in tables.items():
        pd.DataFrame(rows).to_csv(os.path.join(out, f"{k}.csv"), index=False)
    return {k: pd.DataFrame(v) for k, v in tables.items()}


if __name__ == "__main__":
    t = main(sys.argv[1:])
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    print("\nCALIBRATION (clean episodes; *_exceed5pct should be 0.05)\n", t["calibration"].drop(columns=["seed", "ckpt"]).round(2).to_string(index=False))
    for k in ("ablation", "recalibrated"):
        print(f"\n{k.upper()}, AUROC\n", t[k].pivot_table(index=["env", "ckpt", "detector"], columns="family", values="auroc").assign(mean=lambda d: d.mean(axis=1)).round(3).to_string())
    print("\nHELD-OUT THRESHOLDS\n", t["thresholds"].groupby(["nominal_far", "detector"]).mean(numeric_only=True).drop(columns=["seed", "ckpt"]).round(4).to_string())
    print("\nLOCALIZATION\n", t["localization"].groupby(["detector", "family"]).mean(numeric_only=True).drop(columns=["seed", "ckpt"]).round(2).to_string())
