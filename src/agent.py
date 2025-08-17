import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

@dataclass
class AgentConfig:
    state_dim: int
    action_dim: int
    hidden_sizes: Tuple[int, int] = (256, 256)
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 128
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    target_update_interval: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    double_dqn: bool = True
    device: str = "cpu"

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes=(256,256)):
        super().__init__()
        h1, h2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        self.capacity = capacity
        self.ptr = 0
        self.full = False
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, s, a, r, ns, done):
        i = self.ptr
        self.states[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_states[i] = ns
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.full = self.full or self.ptr == 0

    def sample(self, batch_size: int):
        max_i = self.capacity if self.full else self.ptr
        idx = np.random.randint(0, max_i, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )

class DQNAgent:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.q = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_sizes).to(self.device)
        self.q_target = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_sizes).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.replay = ReplayBuffer(cfg.buffer_size, cfg.state_dim)
        self.total_steps = 0
        self.eps = cfg.epsilon_start
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state: np.ndarray) -> int:
        self.total_steps += 1
        # Epsilon decay
        decay = min(1.0, self.total_steps / max(1, self.cfg.epsilon_decay_steps))
        self.eps = self.cfg.epsilon_start + decay * (self.cfg.epsilon_end - self.cfg.epsilon_start)
        if random.random() < self.eps:
            return random.randrange(self.cfg.action_dim)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q(s)
            return int(torch.argmax(q, dim=1).item())

    def update(self):
        if self.replay.ptr < self.cfg.learning_starts and not self.replay.full:
            return None

        s, a, r, ns, d = self.replay.sample(self.cfg.batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        q_vals = self.q(s).gather(1, a)

        with torch.no_grad():
            if self.cfg.double_dqn:
                # action selection from online net, evaluation from target net
                next_actions = torch.argmax(self.q(ns), dim=1, keepdim=True)
                next_q = self.q_target(ns).gather(1, next_actions)
            else:
                next_q = torch.max(self.q_target(ns), dim=1, keepdim=True).values
            targets = r + (1.0 - d) * self.cfg.gamma * next_q

        loss = self.loss_fn(q_vals, targets)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()

        if self.total_steps % self.cfg.target_update_interval == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        return float(loss.item())
