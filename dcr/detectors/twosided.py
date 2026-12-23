from __future__ import annotations
import numpy as np
from dcr.detectors.base import Detector, rolling_sums
from dcr.detectors.predictor import DynamicsPredictor, make_windows


class TwoSidedStat(Detector):
    def __init__(self, full: DynamicsPredictor, masked: DynamicsPredictor | None = None, windows=(8, 32, 128),
                 mode: str = "multiscale", source: str = "full", name: str | None = None, sides: str = "two"):
        self.full, self.masked, self.windows, self.mode, self.source = full, masked, tuple(windows), mode, source
        self.sides = sides
        self.name = name or f"dcr_{mode}_{source}"

    def fit(self, episodes):
        return self

    def _z(self, obs, act, which, obs_target=None, hidden=None):
        T, D = obs.shape
        X, Y, idx = make_windows(obs, act, self.full.k)
        if obs_target is not None:
            Y = obs_target[self.full.k:].astype(np.float32)
        z = np.zeros((T, D), np.float32)
        if len(X):
            if hidden is not None and hidden.any():
                mu, s = self.masked.predict_hidden(X, hidden)
            else:
                mu, s = self.full.predict(X) if which == "full" else self.masked.predict_masked(X)
            z[idx] = (Y - mu) / s
        return z, (idx[0] if len(idx) else T)

    def _stat(self, z, t0):
        T, D = z.shape
        if self.mode == "perstep":
            c = np.abs(np.log(z ** 2 + 1e-8)); c[:t0] = 0; return c
        c = np.zeros((T, D), np.float32)
        for W in (self.windows if self.mode == "multiscale" else self.windows[:1]):
            S, S2, n = rolling_sums(z, W)
            v = (S2 - n) / np.sqrt(2 * n)
            if getattr(self, "sides", "two") == "one":
                c = np.maximum(c, np.maximum(v, 0.0))
            else:
                c = np.maximum(c, np.maximum(np.abs(S / np.sqrt(n)), np.abs(v)))
        c[:t0] = 0
        return c.astype(np.float32)

    def channel_scores(self, obs, act, obs_target=None, hidden=None):
        srcs = ["full", "masked"] if self.source == "both" else [self.source]
        c = None
        for w in srcs:
            z, t0 = self._z(obs, act, w, obs_target, hidden); s = self._stat(z, t0)
            c = s if c is None else np.maximum(c, s)
        return c

    def score(self, obs, act):
        c = self.channel_scores(obs, act)
        return c.max(1), c
