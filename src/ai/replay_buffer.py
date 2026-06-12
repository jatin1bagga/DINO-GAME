"""
replay_buffer.py
================
Experience Replay Memory for the DQN agent.

Why experience replay?
-----------------------
In standard online RL, each transition (s, a, r, s', done) is used once
and discarded. This causes two problems:
  1. Consecutive samples are highly correlated → unstable gradients.
  2. Rare but important transitions (near-misses) are forgotten.

Experience replay solves both by storing transitions in a fixed-size ring
buffer and sampling random mini-batches for training.

This implementation uses a plain Python deque for O(1) appends and
numpy/PyTorch for efficient batch sampling.
"""

import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-size ring buffer that stores (state, action, reward, next_state, done)
    tuples and provides uniform random mini-batch sampling.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions to store.
        When full, the oldest transitions are discarded automatically.
    """

    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)
        self.capacity = capacity

    # ──────────────────────────────────────────────────────────────
    # Storage
    # ──────────────────────────────────────────────────────────────

    def push(
        self,
        state:      np.ndarray,
        action:     int,
        reward:     float,
        next_state: np.ndarray,
        done:       bool,
    ) -> None:
        """
        Add a single transition to the buffer.

        Parameters
        ----------
        state      : numpy array, shape (state_size,)
        action     : int — the action taken
        reward     : float — the reward received
        next_state : numpy array, shape (state_size,)
        done       : bool — True if episode ended after this transition
        """
        self.buffer.append((
            np.asarray(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        ))

    # ──────────────────────────────────────────────────────────────
    # Sampling
    # ──────────────────────────────────────────────────────────────

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        """
        Sample a random mini-batch of transitions.

        Parameters
        ----------
        batch_size : int
        device     : torch.device

        Returns
        -------
        states      : FloatTensor  (batch, state_size)
        actions     : LongTensor   (batch,)
        rewards     : FloatTensor  (batch,)
        next_states : FloatTensor  (batch, state_size)
        dones       : FloatTensor  (batch,)  — 1.0 if done, else 0.0
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Buffer has only {len(self.buffer)} samples; "
                f"requested batch_size={batch_size}."
            )

        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.stack(states),      dtype=torch.float32).to(device),
            torch.tensor(actions,               dtype=torch.long   ).to(device),
            torch.tensor(rewards,               dtype=torch.float32).to(device),
            torch.tensor(np.stack(next_states), dtype=torch.float32).to(device),
            torch.tensor(dones,                 dtype=torch.float32).to(device),
        )

    # ──────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, min_size: int) -> bool:
        """Return True when enough samples exist to start training."""
        return len(self.buffer) >= min_size

    def fill_ratio(self) -> float:
        """Return how full the buffer is, as a fraction in [0, 1]."""
        return len(self.buffer) / self.capacity

    def __repr__(self) -> str:
        return (
            f"ReplayBuffer(size={len(self.buffer)}/{self.capacity}, "
            f"fill={self.fill_ratio():.1%})"
        )
