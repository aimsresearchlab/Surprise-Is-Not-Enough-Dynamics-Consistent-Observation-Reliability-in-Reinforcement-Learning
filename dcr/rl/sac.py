from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field, asdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from dcr.envs.logger import TrajectoryLogger

LOG_STD_MAX = 2
LOG_STD_MIN = -5


@dataclass
class SACConfig:
    env_id: str = "Hopper-v5"
    seed: int = 1
    total_timesteps: int = 1_000_000
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5_000
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    alpha: float = 0.2
    autotune: bool = True
    checkpoints: list[int] = field(default_factory=lambda: [150_000, 500_000, 1_000_000])
    out_dir: str = "data"
    log_trajectories: bool = True
    torch_threads: int = 2
    log_every: int = 5_000

    @property
    def run_name(self) -> str:
        return f"{self.env_id}__sac__s{self.seed}"


class ReplayBuffer:
    def __init__(self, size: int, obs_dim: int, act_dim: int, device):
        self.size, self.device = size, device
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros((size, act_dim), np.float32)
        self.rew = np.zeros((size, 1), np.float32)
        self.done = np.zeros((size, 1), np.float32)
        self.ptr, self.n = 0, 0

    def add(self, o, no, a, r, d):
        i = self.ptr
        self.obs[i], self.next_obs[i], self.act[i], self.rew[i], self.done[i] = o, no, a, r, d
        self.ptr = (self.ptr + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch):
        idx = np.random.randint(0, self.n, size=batch)
        f = lambda x: torch.as_tensor(x[idx], device=self.device)
        return f(self.obs), f(self.act), f(self.next_obs), f(self.rew), f(self.done)


class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + act_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_low, act_high):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, act_dim)
        self.fc_logstd = nn.Linear(256, act_dim)
        self.register_buffer("action_scale", torch.tensor((act_high - act_low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((act_high + act_low) / 2.0, dtype=torch.float32))

    def forward(self, x):
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        mean = self.fc_mean(x)
        log_std = torch.tanh(self.fc_logstd(x))
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t) - torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a, _, m = self.get_action(x)
        return (m if deterministic else a).squeeze(0).numpy()


def make_env(env_id: str, seed: int, traj_dir: str | None):
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if traj_dir is not None:
        env = TrajectoryLogger(env, traj_dir)
    env.action_space.seed(seed)
    return env


def save_policy(actor: Actor, cfg: SACConfig, step: int, path: str):
    torch.save({"actor": actor.state_dict(), "config": asdict(cfg), "step": step,
                "obs_dim": actor.fc1.in_features, "act_dim": actor.fc_mean.out_features,
                "action_scale": actor.action_scale.numpy(), "action_bias": actor.action_bias.numpy()}, path)


def load_policy(path: str) -> Actor:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    low = ck["action_bias"] - ck["action_scale"]
    high = ck["action_bias"] + ck["action_scale"]
    actor = Actor(ck["obs_dim"], ck["act_dim"], low, high)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor


def train(cfg: SACConfig):
    torch.set_num_threads(cfg.torch_threads)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device("cpu")

    run_dir = os.path.join(cfg.out_dir, "policies", cfg.run_name)
    traj_dir = os.path.join(cfg.out_dir, "trajs", cfg.run_name) if cfg.log_trajectories else None
    os.makedirs(run_dir, exist_ok=True)
    env = make_env(cfg.env_id, cfg.seed, traj_dir)
    obs_dim = int(np.prod(env.observation_space.shape)); act_dim = int(np.prod(env.action_space.shape))
    low, high = env.action_space.low, env.action_space.high

    actor = Actor(obs_dim, act_dim, low, high).to(device)
    qf1, qf2 = SoftQNetwork(obs_dim, act_dim), SoftQNetwork(obs_dim, act_dim)
    qf1_t, qf2_t = SoftQNetwork(obs_dim, act_dim), SoftQNetwork(obs_dim, act_dim)
    qf1_t.load_state_dict(qf1.state_dict()); qf2_t.load_state_dict(qf2.state_dict())
    q_opt = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=cfg.q_lr)
    a_opt = optim.Adam(actor.parameters(), lr=cfg.policy_lr)
    if cfg.autotune:
        target_entropy = -float(act_dim)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        al_opt = optim.Adam([log_alpha], lr=cfg.q_lr)
    else:
        alpha = cfg.alpha

    rb = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim, device)
    log_f = open(os.path.join(run_dir, "train_log.csv"), "w"); log_f.write("global_step,episodic_return,episodic_length,sps\n")
    start = time.time()
    obs, _ = env.reset(seed=cfg.seed)
    ckpts = set(cfg.checkpoints)
    for step in range(1, cfg.total_timesteps + 1):
        if step <= cfg.learning_starts:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action, _, _ = actor.get_action(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            action = action.squeeze(0).numpy()
        next_obs, reward, term, trunc, info = env.step(action)
        rb.add(obs, next_obs, action, reward, float(term))
        if "episode" in info:
            sps = int(step / (time.time() - start))
            log_f.write(f"{step},{float(info['episode']['r']):.3f},{int(info['episode']['l'])},{sps}\n"); log_f.flush()
        obs = next_obs
        if term or trunc:
            obs, _ = env.reset()

        if step > cfg.learning_starts:
            o, a, no, r, d = rb.sample(cfg.batch_size)
            with torch.no_grad():
                na, nlogp, _ = actor.get_action(no)
                q_next = torch.min(qf1_t(no, na), qf2_t(no, na)) - alpha * nlogp
                target = r + (1 - d) * cfg.gamma * q_next
            q_loss = F.mse_loss(qf1(o, a), target) + F.mse_loss(qf2(o, a), target)
            q_opt.zero_grad(); q_loss.backward(); q_opt.step()
            if step % cfg.policy_frequency == 0:
                for _ in range(cfg.policy_frequency):
                    pi, logp, _ = actor.get_action(o)
                    actor_loss = (alpha * logp - torch.min(qf1(o, pi), qf2(o, pi))).mean()
                    a_opt.zero_grad(); actor_loss.backward(); a_opt.step()
                    if cfg.autotune:
                        with torch.no_grad():
                            _, logp, _ = actor.get_action(o)
                        alpha_loss = (-log_alpha.exp() * (logp + target_entropy)).mean()
                        al_opt.zero_grad(); alpha_loss.backward(); al_opt.step()
                        alpha = log_alpha.exp().item()
            if step % cfg.target_network_frequency == 0:
                with torch.no_grad():
                    for net, tgt in ((qf1, qf1_t), (qf2, qf2_t)):
                        for p, tp in zip(net.parameters(), tgt.parameters()):
                            tp.data.mul_(1 - cfg.tau).add_(cfg.tau * p.data)

        if step in ckpts:
            save_policy(actor, cfg, step, os.path.join(run_dir, f"actor_{step}.pt"))
            if traj_dir is not None:
                env.flush()
        if step % cfg.log_every == 0:
            print(f"[{cfg.run_name}] step={step} sps={int(step / (time.time() - start))}", flush=True)

    save_policy(actor, cfg, cfg.total_timesteps, os.path.join(run_dir, "actor_final.pt"))
    env.close(); log_f.close()
    return actor
