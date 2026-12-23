from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from dcr.detectors.base import Detector, rolling_sums, rolling_lag1_autocorr
from dcr.detectors.predictor import DynamicsPredictor, make_windows
from dcr.faults.families import FaultSampler, corrupt_episode

GROUPS = {
    "jump": ["jump"],
    "surprise": ["abs_z_full"],
    "twosided": ["z_full", "log_abs_z_full", "log_sigma_full"],
    "window": ["win_mean_full", "win_var_full", "win_ac_full", "log_win_var_diff", "jump"],
    "cross": ["z_masked", "log_abs_z_masked", "win_mean_masked", "win_var_masked"],
}
LADDER = {
    "L1_jump": ["jump"],
    "L2_surprise": ["surprise"],
    "L3_twosided": ["twosided"],
    "L4_window": ["twosided", "window"],
    "L5_cross": ["twosided", "window", "cross"],
}
CLIP = 1e4
ALL_FEATURES = ["jump", "abs_z_full", "z_full", "log_abs_z_full", "log_sigma_full", "win_mean_full", "win_var_full",
                "win_ac_full", "log_win_var_diff", "z_masked", "log_abs_z_masked", "win_mean_masked", "win_var_masked"]


class FeatureExtractor:
    def __init__(self, full: DynamicsPredictor, masked: DynamicsPredictor | None, W: int = 32):
        self.full, self.masked, self.W = full, masked, W

    def fit_scales(self, episodes):
        d = np.concatenate([np.diff(o, axis=0) for o, _ in episodes if len(o) > 1])
        self.jump_s = d.std(0) + 1e-6
        self.diff_var_s = d.var(0) + 1e-8
        X = np.concatenate([make_windows(o, a, self.full.k)[0] for o, a in episodes])
        _, s = self.full.predict(X)
        self.sigma_clean = s.mean(0)
        return self

    def __call__(self, obs, act) -> np.ndarray:
        T, D = obs.shape; W = self.W
        F = {n: np.zeros((T, D), np.float32) for n in ALL_FEATURES}
        F["jump"][1:] = np.abs(np.diff(obs, axis=0)) / self.jump_s
        dif = np.zeros((T, D), np.float32); dif[1:] = np.diff(obs, axis=0)
        _, s2, n = rolling_sums(dif, W); S1, _, _ = rolling_sums(dif, W)
        win_var = np.maximum(s2 / n - (S1 / n) ** 2, 0.0)
        F["log_win_var_diff"] = np.log((win_var + 1e-10) / self.diff_var_s).astype(np.float32)
        X, Y, idx = make_windows(obs, act, self.full.k)
        if len(X):
            mu, s = self.full.predict(X)
            z = np.zeros((T, D), np.float32); z[idx] = (Y - mu) / s
            F["z_full"] = z; F["abs_z_full"] = np.abs(z)
            F["log_abs_z_full"] = np.log(np.abs(z) + 1e-4); F["log_abs_z_full"][:idx[0]] = 0
            ls = np.zeros((T, D), np.float32); ls[idx] = np.log(s / self.sigma_clean); F["log_sigma_full"] = ls
            S, S2, n = rolling_sums(z, W)
            F["win_mean_full"] = (S / np.sqrt(n)).astype(np.float32)
            F["win_var_full"] = ((S2 - n) / np.sqrt(2 * n)).astype(np.float32)
            F["win_ac_full"] = rolling_lag1_autocorr(z, W).astype(np.float32)
            if self.masked is not None:
                mu_m, s_m = self.masked.predict_masked(X)
                zm = np.zeros((T, D), np.float32); zm[idx] = (Y - mu_m) / s_m
                F["z_masked"] = zm; F["log_abs_z_masked"] = np.log(np.abs(zm) + 1e-4); F["log_abs_z_masked"][:idx[0]] = 0
                S, S2, n = rolling_sums(zm, W)
                F["win_mean_masked"] = (S / np.sqrt(n)).astype(np.float32)
                F["win_var_masked"] = ((S2 - n) / np.sqrt(2 * n)).astype(np.float32)
        out = np.stack([F[n] for n in ALL_FEATURES], axis=-1)
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)


class _Head(nn.Module):
    def __init__(self, f, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DCRDetector(Detector):
    def __init__(self, extractor: FeatureExtractor, groups=("twosided", "window", "cross"), name="dcr",
                 epochs=15, seed=0, aggregate="max"):
        self.ext, self.groups, self.name, self.epochs, self.seed, self.aggregate = extractor, groups, name, epochs, seed, aggregate
        feats = []
        for g in groups:
            feats += [f for f in GROUPS[g] if f not in feats]
        self.feat_idx = [ALL_FEATURES.index(f) for f in feats]
        self.feat_names = feats

    def build_training_set(self, episodes, sampler: FaultSampler, scales, rng, n_fault_per_episode=2, clean_frac=1.0):
        Xs, Ys = [], []
        for obs, act in episodes:
            if rng.random() < clean_frac:
                Xs.append(self.ext(obs, act)); Ys.append(np.zeros(obs.shape, bool))
            for _ in range(n_fault_per_episode):
                spec = sampler.sample(episode_len_hint=len(obs))
                if spec.onset >= len(obs) - 5:
                    continue
                co, mask = corrupt_episode(obs, spec, scales, rng)
                Xs.append(self.ext(co, act)); Ys.append(mask)
        return np.concatenate(Xs), np.concatenate(Ys)

    def fit_head(self, Feat: np.ndarray, Lab: np.ndarray, verbose=False, neg_ratio: float = 4.0):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        X = Feat[..., self.feat_idx].reshape(-1, len(self.feat_idx)).astype(np.float32)
        y = Lab.reshape(-1).astype(np.float32)
        pos = np.where(y > 0)[0]; neg = np.where(y == 0)[0]
        if len(neg) > neg_ratio * len(pos) and len(pos) > 0:
            neg = rng.choice(neg, int(neg_ratio * len(pos)), replace=False)
        keep = np.concatenate([pos, neg]); X, y = X[keep], y[keep]
        med = np.median(X, 0); iqr = np.subtract(*np.percentile(X, [75, 25], axis=0))
        self.fm, self.fs = med.astype(np.float32), (np.where(iqr > 1e-6, iqr, X.std(0) + 1e-6) / 1.349).astype(np.float32)
        Xn = np.clip((X - self.fm) / self.fs, -20, 20)
        assert np.isfinite(Xn).all(), "non-finite features"
        X = torch.as_tensor(Xn); y = torch.as_tensor(y)
        self.head = _Head(X.shape[1]); opt = torch.optim.Adam(self.head.parameters(), 1e-3, weight_decay=1e-5)
        pos_w = torch.tensor([(1 - y.mean()) / (y.mean() + 1e-6)])
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        N = len(X); B = 4096
        for ep in range(self.epochs):
            perm = torch.randperm(N); tot = 0
            for i in range(0, N, B):
                b = perm[i:i + B]
                loss = lossf(self.head(X[b]), y[b]); opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.head.parameters(), 5.0); opt.step(); tot += loss.item() * len(b)
            if verbose and ep % 5 == 0:
                print(f"  head[{self.name}] epoch {ep} loss={tot / N:.4f}")
        return self

    def fit(self, episodes, sampler=None, scales=None, rng=None, verbose=False):
        assert sampler is not None
        Feat, Lab = self.build_training_set(episodes, sampler, scales, rng or np.random.default_rng(self.seed))
        return self.fit_head(Feat, Lab, verbose)

    @torch.no_grad()
    def score_features(self, Feat: np.ndarray):
        T, D, _ = Feat.shape
        X = torch.as_tensor(np.clip((Feat[..., self.feat_idx] - self.fm) / self.fs, -20, 20).reshape(-1, len(self.feat_idx)).astype(np.float32))
        p = torch.sigmoid(self.head(X)).numpy().reshape(T, D)
        step = p.max(1) if self.aggregate == "max" else 1 - np.prod(1 - p, axis=1)
        return step.astype(np.float32), p.astype(np.float32)

    def score(self, obs, act):
        return self.score_features(self.ext(obs, act))
