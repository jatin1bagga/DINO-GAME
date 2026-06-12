"""
neural_network.py
=================
PyTorch Deep Q-Network (DQN) architecture used by the Dino AI agent.

Two variants are provided:

  DQN        — standard feed-forward network
  DuelingDQN — splits the output into Value + Advantage streams,
                which typically trains faster and is more stable.

Both accept an 8-dimensional state vector and output Q-values for
each of the 3 discrete actions (nothing / jump / crouch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    """
    Standard Deep Q-Network.

    Architecture:
        Linear(state_size → 256) → ReLU
        Linear(256 → 256)        → ReLU
        Linear(256 → n_actions)

    Parameters
    ----------
    state_size : int
        Dimensionality of the input state vector.
    n_actions : int
        Number of discrete actions.
    """

    def __init__(self, state_size: int = 8, n_actions: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming initialisation for ReLU networks."""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (batch, state_size)

        Returns
        -------
        Tensor of shape (batch, n_actions) — Q-values per action
        """
        return self.net(x)


class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network (Wang et al., 2016).

    Splits the network into two streams:
      - Value stream V(s)        — how good is being in this state?
      - Advantage stream A(s, a) — how much better is action a than average?

    Q(s, a) = V(s) + (A(s,a) − mean_a A(s,a))

    This separation helps the network learn which states are valuable
    without needing to evaluate every action, which is especially
    helpful when many actions have similar Q-values (e.g. "do nothing"
    and "crouch" when no obstacle is near).

    Parameters
    ----------
    state_size : int
    n_actions  : int
    """

    def __init__(self, state_size: int = 8, n_actions: int = 3):
        super().__init__()

        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in [self.feature, self.value_stream, self.advantage_stream]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (batch, state_size)

        Returns
        -------
        Tensor of shape (batch, n_actions) — Q-values
        """
        features   = self.feature(x)
        value      = self.value_stream(features)       # (batch, 1)
        advantages = self.advantage_stream(features)   # (batch, n_actions)

        # Combine: Q = V + (A - mean(A))
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values


def build_network(
    state_size: int = 8,
    n_actions:  int = 3,
    dueling:    bool = True,
) -> nn.Module:
    """
    Factory function — returns the chosen network variant.

    Parameters
    ----------
    state_size : int
    n_actions  : int
    dueling    : bool
        If True, return DuelingDQN (recommended). Otherwise return DQN.
    """
    if dueling:
        return DuelingDQN(state_size, n_actions)
    return DQN(state_size, n_actions)
