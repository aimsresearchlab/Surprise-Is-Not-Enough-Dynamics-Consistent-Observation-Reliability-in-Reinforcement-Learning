from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_windows(obs: np.ndarray, act: np.ndarray, k: int):
    T, D = obs.shape
    A = act.shape[1]
    if T <= k:
        return np.zeros((0, k * (D + A)), np.float32), np.zeros((0, D), np.float32), np.zeros((0,), int)
    xs = []
    for j in range(k):
        xs.append(obs[j:T - k + j])
        xs.append(act[j + 1:T - k + j + 1])
    X = np.concatenate(xs, axis=1).astype(np.float32)
    Y = obs[k:].astype(np.float32)
    return X, Y, np.arange(k, T)


class _MLP(nn.Module):
    def __init__(self, din, dout, hidden=(256, 256)):
        super().__init__()
        layers, d = [], din
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.mu = nn.Linear(d, dout)
        self.logstd = nn.Linear(d, dout)

    def forward(self, x):
        h = self.body(x)
        return self.mu(h), torch.clamp(self.logstd(h), -7.0, 3.0)


class DynamicsPredictor:
    def __init__(self, obs_dim: int, act_dim: int, k: int = 1, hidden=(256, 256), mask_channels: bool = False,
                 lr: float = 1e-3, epochs: int = 30, batch: int = 512, seed: int = 0, device: str = "cpu",
                 residual_target: bool = True):
        self.D, self.A, self.k, self.mask_channels = obs_dim, act_dim, k, mask_channels
        self.lr, self.epochs, self.batch, self.device = lr, epochs, batch, device
        self.residual_target = residual_target and not mask_channels
        torch.manual_seed(seed); np.random.seed(seed)
        din = k * (obs_dim + act_dim) + (obs_dim if mask_channels else 0)
        self.net = _MLP(din, obs_dim, hidden).to(device)
        self.x_mean = np.zeros(k * (obs_dim + act_dim), np.float32); self.x_std = np.ones_like(self.x_mean)
        self.y_mean = np.zeros(obs_dim, np.float32); self.y_std = np.ones(obs_dim, np.float32)
        self.fitted = False

    def _last_obs(self, X: np.ndarray) -> np.ndarray:
        D, A, k = self.D, self.A, self.k
        start = (k - 1) * (D + A)
        return X[:, start:start + D]

    def _targets(self, X, Y):
        return (Y - self._last_obs(X)) if self.residual_target else Y

    def _norm_x(self, X):
        return (X - self.x_mean) / self.x_std

    def _mask_input(self, Xn: torch.Tensor, ch: torch.Tensor | None):
        if not self.mask_channels:
            return Xn
        N = Xn.shape[0]
        ind = torch.zeros(N, self.D, device=Xn.device)
        if ch is None:
            return torch.cat([Xn, ind], 1)
        Xm = Xn.clone()
        idx = torch.arange(N, device=Xn.device)
        for j in range(self.k):
            Xm[idx, j * (self.D + self.A) + ch] = 0.0
        ind[idx, ch] = 1.0
        return torch.cat([Xm, ind], 1)

    def fit(self, X: np.ndarray, Y: np.ndarray, verbose: bool = False, epochs: int | None = None):
        epochs = epochs or self.epochs
        T = self._targets(X, Y)
        self.x_mean, self.x_std = X.mean(0), X.std(0) + 1e-6
        self.y_mean, self.y_std = T.mean(0), T.std(0) + 1e-6
        Xn = torch.as_tensor(self._norm_x(X), device=self.device)
        Tn = torch.as_tensor((T - self.y_mean) / self.y_std, device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        N = len(Xn)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * (N // self.batch + 1)))
        for ep in range(epochs):
            perm = torch.randperm(N)
            tot = 0.0
            for i in range(0, N, self.batch):
                b = perm[i:i + self.batch]
                xb, tb = Xn[b], Tn[b]
                ch = torch.randint(0, self.D, (len(b),)) if self.mask_channels and np.random.rand() < 0.8 else None
                xb = self._mask_input(xb, ch)
                mu, ls = self.net(xb)
                loss = (0.5 * ((tb - mu) / ls.exp()) ** 2 + ls).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(b)
            if verbose and (ep % 5 == 0 or ep == epochs - 1):
                print(f"  predictor epoch {ep} nll={tot / N:.4f}")
        self.fitted = True
        return self

    def partial_fit(self, X, Y, steps: int, opt=None):
        T = self._targets(X, Y)
        Xn = torch.as_tensor(self._norm_x(X), device=self.device)
        Tn = torch.as_tensor((T - self.y_mean) / self.y_std, device=self.device)
        opt = opt or torch.optim.Adam(self.net.parameters(), lr=self.lr)
        N = len(Xn)
        for _ in range(steps):
            b = torch.randint(0, N, (min(self.batch, N),))
            ch = torch.randint(0, self.D, (len(b),)) if self.mask_channels and np.random.rand() < 0.8 else None
            mu, ls = self.net(self._mask_input(Xn[b], ch))
            loss = (0.5 * ((Tn[b] - mu) / ls.exp()) ** 2 + ls).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        return opt

    @torch.no_grad()
    def predict(self, X: np.ndarray):
        Xn = torch.as_tensor(self._norm_x(X), device=self.device)
        mu, ls = self.net(self._mask_input(Xn, None))
        mu = mu.cpu().numpy() * self.y_std + self.y_mean
        std = ls.exp().cpu().numpy() * self.y_std
        if self.residual_target:
            mu = mu + self._last_obs(X)
        return mu, std

    @torch.no_grad()
    def predict_hidden(self, X: np.ndarray, hidden: np.ndarray):
        assert self.mask_channels
        Xn = torch.as_tensor(self._norm_x(X), device=self.device).clone()
        N = len(X); hid = torch.as_tensor(np.asarray(hidden, bool))
        ind = torch.zeros(N, self.D, device=Xn.device); ind[:, hid] = 1.0
        for j in range(self.k):
            blk = j * (self.D + self.A)
            Xn[:, blk:blk + self.D][:, hid] = 0.0
        mu, ls = self.net(torch.cat([Xn, ind], 1))
        mu = mu.cpu().numpy() * self.y_std + self.y_mean
        std = ls.exp().cpu().numpy() * self.y_std
        return mu, std

    @torch.no_grad()
    def predict_masked(self, X: np.ndarray):
        assert self.mask_channels
        N = len(X)
        Xn = torch.as_tensor(self._norm_x(X), device=self.device)
        mu_out = np.empty((N, self.D), np.float32); std_out = np.empty((N, self.D), np.float32)
        for d in range(self.D):
            ch = torch.full((N,), d, dtype=torch.long)
            mu, ls = self.net(self._mask_input(Xn, ch))
            mu_d = mu[:, d].cpu().numpy() * self.y_std[d] + self.y_mean[d]
            mu_out[:, d] = mu_d; std_out[:, d] = ls[:, d].exp().cpu().numpy() * self.y_std[d]
        return mu_out, std_out
