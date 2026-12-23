from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

PLAUSIBILITY_PRESERVING = ("freeze", "lag", "drift")
SURPRISE_VISIBLE = ("spike", "noise", "dropout", "swap")
MIXED = ("gain", "saturation")
ALL_FAMILIES = PLAUSIBILITY_PRESERVING + SURPRISE_VISIBLE + MIXED


@dataclass
class FaultSpec:
    family: str
    channels: tuple[int, ...]
    onset: int
    duration: Optional[int] = None
    params: dict = field(default_factory=dict)
    period: Optional[int] = None

    def active_at(self, t: int) -> bool:
        if t < self.onset:
            return False
        return self.duration is None or self.steps_since_onset(t) < self.duration

    def steps_since_onset(self, t: int) -> int:
        k = t - self.onset
        return k if self.period is None else k % self.period


class FaultProcess:

    def __init__(self, spec: FaultSpec, obs_dim: int, scales: np.ndarray, rng: np.random.Generator):
        self.spec, self.D, self.scales, self.rng = spec, obs_dim, np.asarray(scales, dtype=np.float64), rng
        self.t = 0
        self._history: list[np.ndarray] = []
        self._frozen: Optional[np.ndarray] = None
        self._family_check()

    def _family_check(self):
        f = self.spec.family
        if f not in ALL_FAMILIES:
            raise ValueError(f"unknown family {f}")
        if f == "swap" and len(self.spec.channels) != 2:
            raise ValueError("swap requires exactly two channels")

    def apply(self, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clean = np.asarray(clean, dtype=np.float32)
        t, s, ch = self.t, self.spec, list(self.spec.channels)
        self._history.append(clean.copy())
        mask = np.zeros(self.D, dtype=bool)
        out = clean.copy()
        if s.active_at(t):
            mask[ch] = True
            k = s.steps_since_onset(t)
            p = s.params
            sc = self.scales[ch]
            if s.family == "freeze":
                if self._frozen is None or k == 0:
                    self._frozen = clean[ch].copy()
                out[ch] = self._frozen
            elif s.family == "lag":
                lag = int(p.get("lag", 5))
                src = max(0, t - lag)
                out[ch] = self._history[src][ch]
            elif s.family == "drift":
                rate = float(p.get("rate", 0.01))
                sign = p.get("sign", 1.0)
                out[ch] = clean[ch] + sign * rate * sc * (k + 1)
            elif s.family == "spike":
                prob = float(p.get("prob", 0.1)); mag = float(p.get("mag", 5.0))
                hit = self.rng.random(len(ch)) < prob
                signs = self.rng.choice([-1.0, 1.0], size=len(ch))
                out[ch] = clean[ch] + hit * signs * mag * sc
            elif s.family == "noise":
                std = float(p.get("std", 1.0))
                out[ch] = clean[ch] + self.rng.normal(0.0, std * sc, size=len(ch))
            elif s.family == "dropout":
                out[ch] = 0.0
            elif s.family == "swap":
                a, b = ch
                out[a], out[b] = clean[b], clean[a]
            elif s.family == "gain":
                g = float(p.get("gain", 1.5))
                out[ch] = clean[ch] * g
            elif s.family == "saturation":
                frac = float(p.get("frac", 0.5))
                lim = frac * sc
                out[ch] = np.clip(clean[ch], -lim, lim)
        self.t += 1
        return out.astype(np.float32), mask


DEFAULT_PARAM_RANGES = {
    "freeze": {},
    "lag": {"lag": ("int", 2, 10)},
    "drift": {"rate": ("logu", 0.003, 0.05), "sign": ("choice", (-1.0, 1.0))},
    "spike": {"prob": ("u", 0.05, 0.3), "mag": ("u", 3.0, 8.0)},
    "noise": {"std": ("u", 0.5, 2.0)},
    "dropout": {},
    "swap": {},
    "gain": {"gain": ("choice", (0.5, 0.7, 1.4, 2.0))},
    "saturation": {"frac": ("u", 0.3, 0.8)},
}


class FaultSampler:

    def __init__(self, families: Sequence[str], obs_dim: int, rng: np.random.Generator,
                 n_channels: int | tuple[int, int] = 1, min_onset: int = 20, max_onset: int = 200,
                 param_ranges: dict | None = None, burst: tuple[int, int] | None = None):
        self.families, self.D, self.rng = list(families), obs_dim, rng
        self.n_channels, self.min_onset, self.max_onset = n_channels, min_onset, max_onset
        self.param_ranges = param_ranges or DEFAULT_PARAM_RANGES
        self.burst = burst
        for f in self.families:
            if f not in ALL_FAMILIES:
                raise ValueError(f"unknown family {f}")

    def _sample_param(self, kind_spec):
        kind = kind_spec[0]
        if kind == "int":
            return int(self.rng.integers(kind_spec[1], kind_spec[2] + 1))
        if kind == "u":
            return float(self.rng.uniform(kind_spec[1], kind_spec[2]))
        if kind == "logu":
            return float(np.exp(self.rng.uniform(np.log(kind_spec[1]), np.log(kind_spec[2]))))
        if kind == "choice":
            return kind_spec[1][int(self.rng.integers(len(kind_spec[1])))]
        raise ValueError(kind)

    def sample(self, family: str | None = None, episode_len_hint: int | None = None) -> FaultSpec:
        fam = family or self.families[int(self.rng.integers(len(self.families)))]
        if fam == "swap":
            ch = tuple(int(c) for c in self.rng.choice(self.D, size=2, replace=False))
        else:
            n = self.n_channels if isinstance(self.n_channels, int) else int(self.rng.integers(self.n_channels[0], self.n_channels[1] + 1))
            ch = tuple(sorted(int(c) for c in self.rng.choice(self.D, size=n, replace=False)))
        hi = self.max_onset if episode_len_hint is None else min(self.max_onset, max(self.min_onset, episode_len_hint // 2))
        onset = int(self.rng.integers(self.min_onset, hi + 1))
        params = {k: self._sample_param(v) for k, v in self.param_ranges.get(fam, {}).items()}
        duration, period = self.burst or (None, None)
        return FaultSpec(family=fam, channels=ch, onset=onset, duration=duration, params=params, period=period)


def corrupt_episode(clean_obs: np.ndarray, spec: FaultSpec, scales: np.ndarray, rng: np.random.Generator):
    T, D = clean_obs.shape
    proc = FaultProcess(spec, D, scales, rng)
    out = np.empty_like(clean_obs, dtype=np.float32)
    mask = np.zeros((T, D), dtype=bool)
    for t in range(T):
        out[t], mask[t] = proc.apply(clean_obs[t])
    return out, mask


def lofo_splits(families: Sequence[str] = ALL_FAMILIES):
    fams = list(families)
    for h in fams:
        yield h, [f for f in fams if f != h]
