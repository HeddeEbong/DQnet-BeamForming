"""
Neural network architecture for the Double DQN agent.

Architecture
────────────
A simple Multi-Layer Perceptron (MLP) maps the state vector Sₜ ∈ ℝ⁴ to
Q-value estimates Q(Sₜ, a) for each discrete action a ∈ {0, 1, 2}.

    Input  → FC(128) → ReLU → FC(128) → ReLU → FC(3)  [linear output]

Two identical networks are instantiated:
    • Q-network   — updated every gradient step.
    • Target network — periodically synced via soft (Polyak) update.

The linear output layer produces unbounded Q-values, which is correct for
arbitrary reward scales.  Huber loss (SmoothL1) is used for training
stability against outlier TD targets.

Double DQN (van Hasselt et al., 2016)
───────────────────────────────────────
Standard DQN overestimates Q-values because the same network selects AND
evaluates the greedy action in the Bellman target.  Double DQN decouples
these roles:

    y = r + γ · Q_target(s', argmax_a Q_online(s', a))

This significantly reduces the positive bias in Q-value estimates and
improves policy quality in practice.

Reference:  https://arxiv.org/abs/1509.06461
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    MLP Q-network for discrete action spaces.

    Args:
        state_size:   Dimensionality of the input state vector.
        action_size:  Number of discrete actions (output neurons).
        hidden_sizes: List of hidden-layer widths.  Default [128, 128].
    """

    def __init__(
        self,
        state_size: int = 4,
        action_size: int = 3,
        hidden_sizes: list[int] | None = None,
    ) -> None:
        super().__init__()

        if hidden_sizes is None:
            hidden_sizes = [128, 128]

        layers: list[nn.Module] = []
        in_dim = state_size
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_size))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming uniform init for ReLU layers; zero-bias output layer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: Float tensor of shape (batch, state_size).

        Returns:
            Q-values of shape (batch, action_size).
        """
        return self.net(state)


class RecurrentQNetwork(nn.Module):
    """
    Recurrent Q-network over a short observation history (DRQN-style).

    Input  : flattened window of H per-slot feature vectors, shape (B, H·F).
    Encoder: single-layer GRU(F → hidden_rnn) over the H slots (oldest first);
             the final hidden state summarises the recent SNR / action history.
    Head   : MLP(hidden_rnn → hidden_sizes → action_size).

    Feeding a fixed window (rather than carrying hidden state across replay
    samples) keeps standard uniform experience replay valid.
    """

    def __init__(self, feat_size: int, history: int, action_size: int = 3,
                 hidden_rnn: int = 64, hidden_sizes: list[int] | None = None) -> None:
        super().__init__()
        self.F, self.H = feat_size, history
        self.gru = nn.GRU(feat_size, hidden_rnn, batch_first=True)
        layers: list[nn.Module] = []
        in_dim = hidden_rnn
        for h in (hidden_sizes or [128]):
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_size))
        self.head = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = state.view(state.shape[0], self.H, self.F)
        _, h = self.gru(x)
        return self.head(h[-1])
