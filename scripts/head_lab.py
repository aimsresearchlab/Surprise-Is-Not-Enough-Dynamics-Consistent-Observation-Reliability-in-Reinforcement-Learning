from __future__ import annotations
import os, pickle, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from dcr.envs.logger import load_trajectories, episode_arrays
from dcr.faults.families import ALL_FAMILIES, FaultSampler, corrupt_episode, lofo_splits
from dcr.detectors.dcr import FeatureExtractor, DCRDetector, ALL_FEATURES, GROUPS
from dcr.eval.metrics import auroc

torch.set_num_threads(3)
res_dir, env_id, seed, ckpt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
run = f"{env_id}__sac__s{seed}"
M = pickle.load(open(os.path.join(res_dir, "models.pkl"), "rb")); rolls = pickle.load(open(os.path.join(res_dir, "rollouts.pkl"), "rb"))
full, masked, scales = M["full"], M["masked"], M["scales"]
df = load_trajectories(f"data/trajs/{run}"); df = df[df.global_step < ckpt]
eps = [(o, a) for _, o, a, *_ in episode_arrays(df) if len(o) >= 6][-80:]
D = eps[0][0].shape[1]
exts = {W: FeatureExtractor(full, masked, W=W).fit_scales(eps) for W in (8, 32, 128)}
rng = np.random.default_rng(seed)

def multi_feats(obs, act):
    F32 = exts[32](obs, act)
    extra = []
    for W in (8, 128):
        F = exts[W](obs, act)
        extra.append(F[..., [ALL_FEATURES.index(n) for n in ("win_mean_full", "win_var_full", "win_ac_full", "log_win_var_diff")]])
    return np.concatenate([F32] + extra, axis=-1)
NAMES = ALL_FEATURES + [f"{n}_W{W}" for W in (8, 128) for n in ("win_mean_full", "win_var_full", "win_ac_full", "log_win_var_diff")]

print("building bank", flush=True)
bank_X, bank_y, bank_f = [], [], []
def keep(Fe, lab, n=200):
    idx = np.arange(len(Fe)) if len(Fe) <= n else np.sort(rng.choice(len(Fe), n, replace=False)); return Fe[idx], lab[idx]
for obs, act in eps:
    Fe, lab = keep(multi_feats(obs, act), np.zeros(obs.shape, bool)); bank_X.append(Fe); bank_y.append(lab); bank_f.append(["clean"] * len(Fe))
    for fam in ALL_FAMILIES:
        s = FaultSampler([fam], D, rng).sample(episode_len_hint=len(obs))
        if s.onset >= len(obs) - 5: s.onset = max(1, len(obs) // 3)
        co, mask = corrupt_episode(obs, s, scales, rng)
        Fe, lab = keep(multi_feats(co, act), mask); bank_X.append(Fe); bank_y.append(lab); bank_f.append([fam] * len(Fe))
bank_X, bank_y, bank_f = np.concatenate(bank_X), np.concatenate(bank_y), np.concatenate(bank_f)
print("bank", bank_X.shape, flush=True)
print("eval feats", flush=True)
for fam, rs in rolls.items():
    for r in rs: r["mf"] = multi_feats(r["obs"], r["act"])

L4 = [ALL_FEATURES.index(n) for g in ("twosided", "window") for n in GROUPS[g]]
L4 = list(dict.fromkeys(L4))
MS = L4 + [NAMES.index(f"{n}_W{W}") for W in (8, 128) for n in ("win_mean_full", "win_var_full", "win_ac_full", "log_win_var_diff")]
TS = [NAMES.index(n) for n in ("win_mean_full", "win_var_full")] + [NAMES.index(f"{n}_W{W}") for W in (8, 128) for n in ("win_mean_full", "win_var_full")]

class Lin(nn.Module):
    def __init__(self, f): super().__init__(); self.l = nn.Linear(2 * f, 1)
    def forward(self, x): return self.l(torch.cat([x, x.abs()], -1)).squeeze(-1)

def train_head(idx, fams, kind="mlp", epochs=12):
    sel = np.isin(bank_f, list(fams) + ["clean"])
    X = bank_X[sel][..., idx].reshape(-1, len(idx)); y = bank_y[sel].reshape(-1).astype(np.float32)
    pos = np.where(y > 0)[0]; neg = np.where(y == 0)[0]; neg = rng.choice(neg, min(len(neg), 4 * len(pos)), replace=False)
    k = np.concatenate([pos, neg]); X, y = X[k], y[k]
    med = np.median(X, 0); iqr = np.subtract(*np.percentile(X, [75, 25], axis=0)); fs = np.where(iqr > 1e-6, iqr, X.std(0) + 1e-6) / 1.349
    Xn = torch.as_tensor(np.clip((X - med) / fs, -20, 20).astype(np.float32)); yt = torch.as_tensor(y)
    net = Lin(len(idx)) if kind == "lin" else nn.Sequential(nn.Linear(len(idx), 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1), nn.Flatten(0))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - y.mean()) / y.mean()]))
    for _ in range(epochs):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), 4096):
            b = perm[i:i + 4096]; loss = lossf(net(Xn[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    def score(F):
        with torch.no_grad():
            x = torch.as_tensor(np.clip((F[..., idx] - med) / fs, -20, 20).astype(np.float32))
            return torch.sigmoid(net(x.reshape(-1, len(idx)))).numpy().reshape(F.shape[:2]).max(1)
    return score

def classical_ms(F):
    return np.abs(F[..., TS]).max(-1).max(1)
def classical_32(F):
    return np.abs(F[..., [NAMES.index("win_mean_full"), NAMES.index("win_var_full")]]).max(-1).max(1)

rows = []
variants = {"mlp_L4": (L4, "mlp"), "lin_L4": (L4, "lin"), "mlp_MS": (MS, "mlp"), "lin_MS": (MS, "lin"), "lin_TS": (TS, "lin")}
for h, tr in lofo_splits(ALL_FAMILIES):
    scorers = {k: train_head(idx, tr, kind) for k, (idx, kind) in variants.items()}
    scorers["classical_W32"] = classical_32; scorers["classical_multiscale"] = classical_ms
    for name, sc in scorers.items():
        ys = np.concatenate([r["mask"].any(1) for r in rolls["clean"] + rolls[h]]); ss = np.concatenate([sc(r["mf"]) for r in rolls["clean"] + rolls[h]])
        rows.append({"variant": name, "family": h, "auroc": auroc(ys, ss)})
    print("done", h, flush=True)
piv = pd.DataFrame(rows).pivot(index="variant", columns="family", values="auroc").round(3); piv["mean"] = piv.mean(1).round(3)
print(piv.to_string()); piv.to_csv(os.path.join(res_dir, "head_lab.csv"))
