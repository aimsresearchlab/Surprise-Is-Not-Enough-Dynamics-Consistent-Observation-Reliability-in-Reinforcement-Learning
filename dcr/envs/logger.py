from __future__ import annotations

import os
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd


class TrajectoryLogger(gym.Wrapper):
    def __init__(self, env: gym.Env, out_dir: str, chunk_steps: int = 50_000, enabled: bool = True):
        super().__init__(env)
        self.out_dir = out_dir
        self.chunk_steps = chunk_steps
        self.enabled = enabled
        os.makedirs(out_dir, exist_ok=True)
        self._chunk_idx = 0
        self._episode = -1
        self._t = 0
        self._global = 0
        self._buf: dict[str, list] = self._new_buf()
        self._last_obs: Optional[np.ndarray] = None

    @staticmethod
    def _new_buf():
        return {k: [] for k in ["global_step", "episode", "t", "obs", "action", "reward", "terminated", "truncated", "qpos", "qvel"]}

    def _true_state(self):
        d = self.env.unwrapped.data
        return d.qpos.copy(), d.qvel.copy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._episode += 1
        self._t = 0
        self._last_obs = np.asarray(obs, dtype=np.float32)
        self._last_state = self._true_state()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.enabled:
            qpos, qvel = self._true_state()
            b = self._buf
            b["global_step"].append(self._global)
            b["episode"].append(self._episode)
            b["t"].append(self._t + 1)
            b["obs"].append(np.asarray(obs, dtype=np.float32))
            b["action"].append(np.asarray(action, dtype=np.float32))
            b["reward"].append(float(reward))
            b["terminated"].append(bool(terminated))
            b["truncated"].append(bool(truncated))
            b["qpos"].append(qpos.astype(np.float32))
            b["qvel"].append(qvel.astype(np.float32))
            if len(b["global_step"]) >= self.chunk_steps:
                self.flush()
        self._t += 1
        self._global += 1
        return obs, reward, terminated, truncated, info

    def flush(self):
        if not self._buf["global_step"]:
            return
        b = self._buf
        df = pd.DataFrame({
            "global_step": np.asarray(b["global_step"], dtype=np.int64),
            "episode": np.asarray(b["episode"], dtype=np.int64),
            "t": np.asarray(b["t"], dtype=np.int32),
            "reward": np.asarray(b["reward"], dtype=np.float32),
            "terminated": np.asarray(b["terminated"]),
            "truncated": np.asarray(b["truncated"]),
        })
        for k in ["obs", "action", "qpos", "qvel"]:
            df[k] = list(np.stack(b[k]))
        path = os.path.join(self.out_dir, f"chunk_{self._chunk_idx:04d}.parquet")
        df.to_parquet(path, index=False)
        self._chunk_idx += 1
        self._buf = self._new_buf()

    def close(self):
        self.flush()
        return self.env.close()


def load_trajectories(dir_or_files) -> pd.DataFrame:
    import glob
    if isinstance(dir_or_files, str) and os.path.isdir(dir_or_files):
        files = sorted(glob.glob(os.path.join(dir_or_files, "chunk_*.parquet")))
    else:
        files = sorted(dir_or_files)
    dfs = [pd.read_parquet(f) for f in files]
    if not dfs:
        raise FileNotFoundError(f"no chunks in {dir_or_files}")
    df = pd.concat(dfs, ignore_index=True).sort_values("global_step").reset_index(drop=True)
    return df


def episode_arrays(df: pd.DataFrame):
    for ep, g in df.groupby("episode", sort=True):
        g = g.sort_values("t")
        yield (
            int(ep),
            np.stack(g["obs"].to_numpy()),
            np.stack(g["action"].to_numpy()),
            np.stack(g["qpos"].to_numpy()),
            np.stack(g["qvel"].to_numpy()),
            g["terminated"].to_numpy(),
            g["truncated"].to_numpy(),
        )
