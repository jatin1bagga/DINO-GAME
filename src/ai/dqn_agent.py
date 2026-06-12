"""
dqn_agent.py
============
Deep Q-Network (DQN) agent with Double DQN and Dueling architecture.

Key ideas implemented
----------------------
1. **Double DQN** — use the *online* network to choose the best next action,
   but the *target* network to evaluate it. This breaks the harmful feedback
   loop of standard DQN and reduces overestimation of Q-values.

2. **Target network** — a slowly-updated copy of the online network that
   provides stable regression targets. Synced every `target_sync_freq` steps.

3. **Epsilon-greedy exploration** — with probability ε, pick a random action;
   otherwise pick the greedy action (argmax Q). ε decays from 1.0 → 0.01
   over training so the agent explores early and exploits later.

4. **Gradient clipping** — clips gradient norms to 10 to prevent instability.

5. **Checkpoint save/load** — the full training state (weights, optimizer,
   epsilon, step counter) is serialised so training can resume exactly.
"""

import os
import random
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .neural_network import build_network
from .replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


class DQNAgent:
    """
    Double DQN agent for the Chrome Dino game.

    Parameters
    ----------
    state_size       : int   — input feature dimensionality (default 8)
    n_actions        : int   — number of discrete actions (default 3)
    lr               : float — Adam learning rate
    gamma            : float — discount factor γ
    epsilon_start    : float — initial exploration probability
    epsilon_min      : float — minimum exploration probability
    epsilon_decay    : float — multiplicative decay per episode
    batch_size       : int   — mini-batch size for each training step
    buffer_capacity  : int   — experience replay buffer size
    min_replay_size  : int   — minimum transitions before training starts
    target_sync_freq : int   — steps between target network syncs
    dueling          : bool  — use Dueling DQN architecture
    device           : str   — 'cpu', 'cuda', or 'auto'
    """

    def __init__(
        self,
        state_size:       int   = 8,
        n_actions:        int   = 3,
        lr:               float = 1e-3,
        gamma:            float = 0.99,
        epsilon_start:    float = 1.0,
        epsilon_min:      float = 0.01,
        epsilon_decay:    float = 0.995,
        batch_size:       int   = 64,
        buffer_capacity:  int   = 50_000,
        min_replay_size:  int   = 1_000,
        target_sync_freq: int   = 1_000,
        dueling:          bool  = True,
        device:           str   = "auto",
    ):
        self.state_size       = state_size
        self.n_actions        = n_actions
        self.gamma            = gamma
        self.epsilon          = epsilon_start
        self.epsilon_min      = epsilon_min
        self.epsilon_decay    = epsilon_decay
        self.batch_size       = batch_size
        self.min_replay_size  = min_replay_size
        self.target_sync_freq = target_sync_freq

        # Device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        logger.info("DQNAgent using device: %s", self.device)

        # Networks
        self.online_net = build_network(state_size, n_actions, dueling).to(self.device)
        self.target_net = build_network(state_size, n_actions, dueling).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()   # target net is never trained directly

        # Optimiser
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # Counters
        self.step_count    = 0   # total environment steps
        self.episode_count = 0   # completed episodes

        # Stats (updated each training step)
        self.last_loss: Optional[float] = None

    # ──────────────────────────────────────────────────────────────
    # Action selection
    # ──────────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Epsilon-greedy action selection.

        During training: explore randomly with probability ε,
                         otherwise exploit the greedy policy.
        During evaluation (training=False): always greedy.

        Parameters
        ----------
        state    : np.ndarray — current observation
        training : bool

        Returns
        -------
        int — action index (0, 1, or 2)
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)

        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_net(state_t)
        return int(q_values.argmax(dim=1).item())

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return raw Q-values for all actions (useful for visualisation)."""
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.online_net(state_t)
        return q.squeeze(0).cpu().numpy()

    # ──────────────────────────────────────────────────────────────
    # Memory
    # ──────────────────────────────────────────────────────────────

    def remember(
        self,
        state:      np.ndarray,
        action:     int,
        reward:     float,
        next_state: np.ndarray,
        done:       bool,
    ) -> None:
        """Store one transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.step_count += 1

    # ──────────────────────────────────────────────────────────────
    # Training step
    # ──────────────────────────────────────────────────────────────

    def train_step(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update.

        Returns
        -------
        float | None — Huber loss value, or None if buffer not ready yet.
        """
        if not self.replay_buffer.is_ready(self.min_replay_size):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size, device=self.device
        )

        # ── Current Q-values ──────────────────────────────────────
        # Q(s, a) for the actions actually taken
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Target Q-values (Double DQN) ──────────────────────────
        with torch.no_grad():
            # Online net selects the best *next* action
            next_actions = self.online_net(next_states).argmax(dim=1)
            # Target net evaluates its Q-value (more stable targets)
            next_q = self.target_net(next_states).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            # Bellman equation: r + γ * Q(s', a*) * (1 - done)
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        # ── Huber loss (less sensitive to outlier rewards than MSE) ─
        loss = F.smooth_l1_loss(current_q, target_q)

        # ── Backpropagation ───────────────────────────────────────
        self.optimizer.zero_grad()
        loss.backward()
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ── Sync target network periodically ─────────────────────
        if self.step_count % self.target_sync_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
            logger.debug("Target network synced at step %d", self.step_count)

        self.last_loss = loss.item()
        return self.last_loss

    # ──────────────────────────────────────────────────────────────
    # Epsilon decay
    # ──────────────────────────────────────────────────────────────

    def decay_epsilon(self) -> None:
        """
        Decay epsilon after each episode.
        Call once per episode, not per step.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

    # ──────────────────────────────────────────────────────────────
    # Checkpoint save / load
    # ──────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """
        Save full agent state (weights + optimiser + training state).

        Parameters
        ----------
        path : str — file path, e.g. 'models/best_model.pth'
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_net":    self.online_net.state_dict(),
                "target_net":    self.target_net.state_dict(),
                "optimizer":     self.optimizer.state_dict(),
                "epsilon":       self.epsilon,
                "step_count":    self.step_count,
                "episode_count": self.episode_count,
                "state_size":    self.state_size,
                "n_actions":     self.n_actions,
            },
            path,
        )
        logger.info("Checkpoint saved → %s", path)

    def load(self, path: str) -> None:
        """
        Load agent state from a checkpoint.

        Parameters
        ----------
        path : str — path to a .pth file created by save()
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon       = ckpt.get("epsilon",       self.epsilon_min)
        self.step_count    = ckpt.get("step_count",    0)
        self.episode_count = ckpt.get("episode_count", 0)
        logger.info(
            "Checkpoint loaded ← %s  (episode=%d, ε=%.4f)",
            path, self.episode_count, self.epsilon,
        )

    # ──────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────

    def set_eval_mode(self) -> None:
        """Switch to evaluation mode (greedy, no training)."""
        self.online_net.eval()

    def set_train_mode(self) -> None:
        """Switch back to training mode."""
        self.online_net.train()

    @property
    def is_warming_up(self) -> bool:
        """True while the replay buffer is still filling up."""
        return not self.replay_buffer.is_ready(self.min_replay_size)

    def __repr__(self) -> str:
        return (
            f"DQNAgent(state={self.state_size}, actions={self.n_actions}, "
            f"ε={self.epsilon:.4f}, steps={self.step_count}, "
            f"buffer={len(self.replay_buffer)}/{self.replay_buffer.capacity})"
        )
