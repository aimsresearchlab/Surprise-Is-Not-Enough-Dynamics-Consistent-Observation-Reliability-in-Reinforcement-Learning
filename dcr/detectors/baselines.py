from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from dcr.detectors.base import Detector, rolling_sums
from dcr.detectors.predictor import DynamicsPredictor, make_windows


def _stack_windows(episodes, k):
    Xs, Ys = [], []
    for obs, act in episodes:
        X, Y, _ = make_windows(obs, act, k)
        if len(X):
            Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


class TemporalJump(Detector):
    name = "temporal_jump"

    def fit(self, episodes):
        d = np.concatenate([np.diff(o, axis=0) for o, _ in episodes if len(o) > 1])
        self.s = d.std(0) + 1e-6
        return self

    def score(self, obs, act):
        T, D = obs.shape
        c = np.zeros((T, D), np.float32)
        c[1:] = np.abs(np.diff(obs, axis=0)) / self.s
        return c.max(1), c


class InnovationGate(Detector):

    def __init__(self, predictor: DynamicsPredictor, norm: str = "residual"):
        self.p, self.norm = predictor, norm
        self.name = f"innovation_{norm}"

    def fit(self, episodes):
        k = self.p.k
        if not self.p.fitted:
            X, Y = _stack_windows(episodes, k); self.p.fit(X, Y)
        X, Y = _stack_windows(episodes, k)
        mu, _ = self.p.predict(X)
        self.res_std = (Y - mu).std(0) + 1e-6
        self.obs_std = np.concatenate([o for o, _ in episodes]).std(0) + 1e-6
        return self

    def residuals(self, obs, act):
        X, Y, idx = make_windows(obs, act, self.p.k)
        T, D = obs.shape
        e = np.zeros((T, D), np.float32); s = np.ones((T, D), np.float32)
        if len(X):
            mu, std = self.p.predict(X)
            e[idx] = Y - mu; s[idx] = std
        return e, s

    def score(self, obs, act):
        e, s = self.residuals(obs, act)
        if self.norm == "residual":
            c = np.abs(e) / s
        elif self.norm == "static":
            c = np.abs(e) / self.res_std
        else:
            c = np.abs(e) / self.obs_std
        return c.max(1), c


class TwoSidedInnovation(InnovationGate):

    def __init__(self, predictor, W: int = 32):
        super().__init__(predictor, norm="residual"); self.W = W; self.name = f"two_sided_innovation_W{W}"

    def score(self, obs, act):
        e, s = self.residuals(obs, act)
        z = e / s
        S, S2, n = rolling_sums(z, self.W)
        mean_stat = S / np.sqrt(n)
        var_stat = (S2 - n) / np.sqrt(2 * n)
        c = np.maximum(np.abs(mean_stat), np.abs(var_stat)).astype(np.float32)
        return c.max(1), c


class _AE(nn.Module):
    def __init__(self, D, h=64, z=None):
        super().__init__()
        z = z or max(2, D // 3)
        self.enc = nn.Sequential(nn.Linear(D, h), nn.SiLU(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.Linear(z, h), nn.SiLU(), nn.Linear(h, D))

    def forward(self, x):
        return self.dec(self.enc(x))


class ReconstructionError(Detector):
    name = "reconstruction_ae"

    def __init__(self, epochs=30, seed=0):
        self.epochs, self.seed = epochs, seed

    def fit(self, episodes):
        torch.manual_seed(self.seed)
        O = np.concatenate([o for o, _ in episodes]).astype(np.float32)
        self.m, self.s = O.mean(0), O.std(0) + 1e-6
        On = torch.as_tensor((O - self.m) / self.s)
        self.ae = _AE(O.shape[1]); opt = torch.optim.Adam(self.ae.parameters(), 1e-3)
        for _ in range(self.epochs):
            perm = torch.randperm(len(On))
            for i in range(0, len(On), 512):
                b = On[perm[i:i + 512]]
                loss = ((self.ae(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            r = (self.ae(On) - On).numpy()
        self.rs = r.std(0) + 1e-6
        return self

    def score(self, obs, act):
        with torch.no_grad():
            On = torch.as_tensor((obs - self.m) / self.s, dtype=torch.float32)
            c = (np.abs((self.ae(On) - On).numpy()) / self.rs).astype(np.float32)
        return c.max(1), c


class ProbabilisticEnsemble(Detector):

    def __init__(self, obs_dim, act_dim, K=5, k=1, epochs=30, mode="nll", seed=0, members=None):
        self.K, self.k, self.mode = K, k, mode
        self.members = members or [DynamicsPredictor(obs_dim, act_dim, k=k, epochs=epochs, seed=seed * 100 + i) for i in range(K)]
        self.name = f"pedm_{mode}"

    def fit(self, episodes):
        X, Y = _stack_windows(episodes, self.k)
        rng = np.random.default_rng(0)
        for m in self.members:
            if not m.fitted:
                idx = rng.integers(0, len(X), len(X))
                m.fit(X[idx], Y[idx])
        nll, dis = self._stats(X, Y)
        self.nll_m, self.nll_s = nll.mean(0), nll.std(0) + 1e-6
        self.dis_s = dis.std(0) + 1e-6
        return self

    def _stats(self, X, Y):
        mus, stds = zip(*[m.predict(X) for m in self.members])
        mus, stds = np.stack(mus), np.stack(stds)
        nll = (0.5 * ((Y[None] - mus) / stds) ** 2 + np.log(stds)).mean(0)
        dis = mus.std(0)
        return nll, dis

    def score(self, obs, act):
        X, Y, idx = make_windows(obs, act, self.k)
        T, D = obs.shape
        c = np.zeros((T, D), np.float32)
        if len(X):
            nll, dis = self._stats(X, Y)
            c[idx] = ((nll - self.nll_m) / self.nll_s) if self.mode == "nll" else dis / self.dis_s
        return c.max(1), c


class DEXTER(Detector):

    def __init__(self, W: int = 32, n_estimators: int = 200, seed: int = 0, max_windows: int = 40000):
        self.W, self.n_estimators, self.seed, self.max_windows = W, n_estimators, seed, max_windows
        self.name = f"dexter_W{W}"

    def _feats(self, obs):
        T, D = obs.shape; W = self.W
        F = np.zeros((T, D, 8), np.float32)
        t_idx = np.arange(W) - (W - 1) / 2
        for t in range(T):
            w = obs[max(0, t - W + 1):t + 1]
            n = len(w)
            m, s = w.mean(0), w.std(0)
            F[t, :, 0] = m; F[t, :, 1] = s; F[t, :, 2] = w.min(0); F[t, :, 3] = w.max(0)
            if n > 1:
                d = np.diff(w, axis=0)
                F[t, :, 4] = np.abs(d).mean(0)
                wc = w - m
                F[t, :, 5] = (wc[1:] * wc[:-1]).sum(0) / ((wc ** 2).sum(0) + 1e-8)
                ti = np.arange(n) - (n - 1) / 2
                F[t, :, 6] = (ti[:, None] * wc).sum(0) / ((ti ** 2).sum() + 1e-8)
                F[t, :, 7] = (np.abs(d) < 1e-9).mean(0)
        return F.reshape(T, D * 8)

    def fit(self, episodes):
        from sklearn.ensemble import IsolationForest
        Fs = [self._feats(o) for o, _ in episodes]
        F = np.concatenate(Fs)
        rng = np.random.default_rng(self.seed)
        if len(F) > self.max_windows:
            F = F[rng.choice(len(F), self.max_windows, replace=False)]
        self.fm, self.fs = F.mean(0), F.std(0) + 1e-6
        self.forest = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1).fit((F - self.fm) / self.fs)
        return self

    def score(self, obs, act):
        F = (self._feats(obs) - self.fm) / self.fs
        return (-self.forest.score_samples(F)).astype(np.float32), None
