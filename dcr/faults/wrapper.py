from __future__ import annotations

import gymnasium as gym
import numpy as np

from dcr.faults.families import FaultProcess, FaultSampler, FaultSpec


class FaultInjectionWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, sampler: FaultSampler | None, scales: np.ndarray, p_fault: float = 0.5,
                 seed: int = 0, fixed_spec: FaultSpec | None = None):
        super().__init__(env)
        self.sampler, self.scales, self.p_fault = sampler, np.asarray(scales), p_fault
        self.rng = np.random.default_rng(seed)
        self.fixed_spec = fixed_spec
        self.proc: FaultProcess | None = None
        self.D = int(np.prod(env.observation_space.shape))
        self.current_spec: FaultSpec | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.proc, self.current_spec = None, None
        spec = self.fixed_spec
        if spec is None and self.sampler is not None and self.rng.random() < self.p_fault:
            spec = self.sampler.sample()
        if spec is not None:
            self.current_spec = spec
            self.proc = FaultProcess(spec, self.D, self.scales, self.rng)
        obs = np.asarray(obs, dtype=np.float32)
        info = dict(info); info["clean_obs"] = obs.copy(); info["fault_mask"] = np.zeros(self.D, bool); info["fault_active"] = False
        if self.proc is not None:
            obs, _ = self.proc.apply(obs)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        obs = np.asarray(obs, dtype=np.float32)
        info = dict(info); info["clean_obs"] = obs.copy()
        if self.proc is not None:
            obs, mask = self.proc.apply(obs)
        else:
            mask = np.zeros(self.D, bool)
        info["fault_mask"] = mask; info["fault_active"] = bool(mask.any())
        info["fault_family"] = self.current_spec.family if self.current_spec else "none"
        return obs, r, term, trunc, info
