from __future__ import annotations
import numpy as np


class Detector:
    name: str = "base"

    def fit(self, episodes: list[tuple[np.ndarray, np.ndarray]]):
        return self

    def score(self, obs: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError


def rolling_sums(x: np.ndarray, W: int):
    T = x.shape[0]
    cs = np.cumsum(x, axis=0); cs2 = np.cumsum(x * x, axis=0)
    cs = np.concatenate([np.zeros_like(cs[:1]), cs]); cs2 = np.concatenate([np.zeros_like(cs2[:1]), cs2])
    idx = np.arange(1, T + 1); lo = np.maximum(0, idx - W)
    s = cs[idx] - cs[lo]; s2 = cs2[idx] - cs2[lo]
    n = (idx - lo).astype(np.float64)
    shape = (T,) + (1,) * (x.ndim - 1)
    return s, s2, n.reshape(shape)


def rolling_lag1_autocorr(x: np.ndarray, W: int):
    T = x.shape[0]
    if T < 2:
        return np.zeros_like(x)
    prod = np.concatenate([np.zeros_like(x[:1]), x[1:] * x[:-1]])
    sp, _, n = rolling_sums(prod, W)
    _, s2, _ = rolling_sums(x, W)
    return sp / (s2 + 1e-8)
