from __future__ import annotations

import numpy as np
import gymnasium as gym

from dcr.faults.families import FaultSampler, FaultSpec
from dcr.faults.wrapper import FaultInjectionWrapper


class SensorNoise(gym.ObservationWrapper):

    def __init__(self, env, std: np.ndarray, seed: int):
        super().__init__(env)
        self.std, self.rng = np.asarray(std), np.random.default_rng(seed)

    def observation(self, obs):
        return (obs + self.rng.normal(size=obs.shape) * self.std).astype(np.float32)


def rollout_episodes(actor, env_id: str, n: int, scales: np.ndarray, seed: int, family: str | None = None,
                     sampler_kwargs: dict | None = None, deterministic: bool = True, max_steps: int | None = None,
                     substitute_fn=None, obs_noise: float = 0.0):
    env = gym.make(env_id)
    if obs_noise > 0:
        env = SensorNoise(env, obs_noise * np.asarray(scales), seed + 54321)
    D = int(np.prod(env.observation_space.shape))
    sampler = None
    if family is not None:
        sampler = FaultSampler([family], D, np.random.default_rng(seed + 12345), **(sampler_kwargs or {}))
    w = FaultInjectionWrapper(env, sampler, scales, p_fault=1.0 if family else 0.0, seed=seed)
    out = []
    for ep in range(n):
        obs, info = w.reset(seed=seed * 1000 + ep)
        if substitute_fn is not None and hasattr(substitute_fn, "reset"):
            substitute_fn.reset()
        O, C, A, M, R = [], [], [], [], 0.0
        obs_hist, act_hist = [obs], []
        t = 0
        while True:
            pol_obs = obs if substitute_fn is None else substitute_fn(np.array(obs_hist), np.array(act_hist) if act_hist else np.zeros((0, env.action_space.shape[0]), np.float32), info)
            a = actor.act(pol_obs, deterministic=deterministic)
            obs, r, term, trunc, info = w.step(a)
            O.append(obs); C.append(info["clean_obs"]); A.append(a.astype(np.float32)); M.append(info["fault_mask"]); R += r
            obs_hist.append(obs); act_hist.append(a)
            t += 1
            if term or trunc or (max_steps and t >= max_steps):
                break
        spec: FaultSpec | None = w.current_spec
        out.append({"obs": np.array(O, np.float32), "clean_obs": np.array(C, np.float32), "act": np.array(A, np.float32),
                    "mask": np.array(M, bool), "family": spec.family if spec else "clean",
                    "onset": (spec.onset - 1) if spec else None,
                    "channels": spec.channels if spec else (), "params": spec.params if spec else {}, "ret": R, "len": t})
    env.close()
    return out
