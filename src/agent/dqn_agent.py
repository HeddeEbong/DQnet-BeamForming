"""
Double DQN agent for mmWave beam management.

Training algorithm
──────────────────
1.  Collect transition (sₜ, aₜ, rₜ, sₜ₊₁) using an ε-greedy policy.
2.  Store in replay buffer.
3.  Sample a mini-batch of B transitions.
4.  Compute Double DQN targets:
        aₜ* = argmax_a  Q_online(sₜ₊₁, a)          [action selection: online net]
        y   = rₜ + γ(1−done)·Q_target(sₜ₊₁, aₜ*)   [value estimation: target net]
5.  Update online network: minimise Huber loss between Q(sₜ, aₜ) and y.
6.  Soft-update the target network:
        θ_target ← τ·θ_online + (1−τ)·θ_target

ε-greedy annealing
──────────────────
Linear decay:  ε(t) = max(ε_end, ε_start − t · (ε_start − ε_end) / T)

Starting at ε = 1.0 (pure exploration), ε decays to ε_end = 0.05 over
EPS_DECAY_STEPS gradient steps.  This schedule is standard from Mnih et al.,
2015 (Atari DQN).

References
──────────
• van Hasselt, Guez & Silver, "Deep Reinforcement Learning with Double
  Q-learning", AAAI 2016.  https://arxiv.org/abs/1509.06461
• Mnih et al., "Human-level control through DRL", Nature 2015.
• PyTorch DQN tutorial:
  https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""

import numpy as np
import torch
import torch.nn as nn

from src.agent.networks import QNetwork
from src.agent.replay_buffer import ReplayBuffer


class DoubleDQNAgent:
    """
    Off-policy Double DQN agent.

    Args:
        state_size:         Observation dimensionality.
        action_size:        Number of discrete actions.
        hidden_sizes:       Hidden layer widths for the Q-network MLP.
        learning_rate:      Adam optimiser learning rate.
        gamma:              Discount factor γ.
        tau:                Soft target-network update coefficient.
        grad_clip_norm:     Gradient L₂-norm clipping threshold.
        buffer_capacity:    Replay buffer size.
        batch_size:         Mini-batch size.
        warmup_steps:       Transitions collected before the first gradient step.
        eps_start:          Initial ε for ε-greedy exploration.
        eps_end:            Final ε.
        eps_decay_steps:    Linear annealing window (in gradient steps).
        seed:               RNG seed.
        device:             Torch device string or None (auto-detect).
    """

    def __init__(
        self,
        state_size     : int   = 4,
        action_size    : int   = 3,
        hidden_sizes   : list[int] | None = None,
        learning_rate  : float = 1e-3,
        gamma          : float = 0.99,
        tau            : float = 1e-3,
        grad_clip_norm : float = 10.0,
        buffer_capacity: int   = 50_000,
        batch_size     : int   = 32,
        warmup_steps   : int   = 1_000,
        eps_start      : float = 1.0,
        eps_end        : float = 0.05,
        eps_decay_steps: int   = 300_000,
        seed           : int   = 42,
        device         : str | None = None,
        network_factory = None,
    ) -> None:
        self.action_size     = action_size
        self.gamma           = gamma
        self.tau             = tau
        self.grad_clip_norm  = grad_clip_norm
        self.batch_size      = batch_size
        self.warmup_steps    = warmup_steps
        self.eps_start       = eps_start
        self.eps_end         = eps_end
        self.eps_decay_steps = eps_decay_steps

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)

        # ── Networks ──────────────────────────────────────────────────────────
        _hidden = hidden_sizes or [128, 128]
        make = network_factory or (lambda: QNetwork(state_size, action_size, _hidden))
        self.q_net      = make().to(self.device)
        self.target_net = make().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        # ── Optimiser & loss ──────────────────────────────────────────────────
        self.optimiser = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.criterion = nn.SmoothL1Loss()   # Huber loss — robust to outlier TD errors

        # ── Replay buffer ─────────────────────────────────────────────────────
        self.buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)

        # ── Counters ──────────────────────────────────────────────────────────
        self._total_steps   : int   = 0
        self._gradient_steps: int   = 0
        self.losses         : list[float] = []

    # ─── Public API ───────────────────────────────────────────────────────────

    @property
    def epsilon(self) -> float:
        """Current ε computed by linear annealing."""
        progress = min(self._total_steps / max(self.eps_decay_steps, 1), 1.0)
        return self.eps_end + (self.eps_start - self.eps_end) * (1.0 - progress)

    def select_action(self, state: np.ndarray) -> int:
        """
        ε-greedy action selection.

        Args:
            state: Observation array of shape (state_size,).

        Returns:
            Integer action index.
        """
        self._total_steps += 1

        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.action_size))

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals = self.q_net(s)
            return int(q_vals.argmax(dim=1).item())

    def store(
        self,
        state     : np.ndarray,
        action    : int,
        reward    : float,
        next_state: np.ndarray,
        done      : bool,
    ) -> None:
        """Push a transition into the replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        """
        Sample a mini-batch and perform one gradient update.

        Returns:
            Scalar loss value, or None if the buffer is not yet warm.
        """
        if not self.buffer.is_ready(self.warmup_steps):
            return None
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, device=self.device
        )

        # ── Current Q-values ──────────────────────────────────────────────────
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Double DQN target ─────────────────────────────────────────────────
        with torch.no_grad():
            # Action selection: online network
            next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
            # Value estimation: target network
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * next_q_values * (1.0 - dones)

        loss = self.criterion(q_values, targets)

        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip_norm)
        self.optimiser.step()

        self._soft_update_target()
        self._gradient_steps += 1

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        return loss_val

    def save(self, path: str) -> None:
        """Checkpoint the online Q-network weights."""
        torch.save({
            "q_net_state_dict"    : self.q_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimiser_state_dict" : self.optimiser.state_dict(),
            "total_steps"          : self._total_steps,
            "gradient_steps"       : self._gradient_steps,
        }, path)

    def load(self, path: str) -> None:
        """Restore weights from a checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net_state_dict"])
        self.target_net.load_state_dict(ckpt["target_net_state_dict"])
        self.optimiser.load_state_dict(ckpt["optimiser_state_dict"])
        self._total_steps    = ckpt.get("total_steps", 0)
        self._gradient_steps = ckpt.get("gradient_steps", 0)
        self.target_net.eval()

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _soft_update_target(self) -> None:
        """
        Polyak averaging:  θ_target ← τ·θ_online + (1−τ)·θ_target

        Smoother than hard updates and improves training stability.
        """
        for t_param, o_param in zip(self.target_net.parameters(), self.q_net.parameters()):
            t_param.data.copy_(self.tau * o_param.data + (1.0 - self.tau) * t_param.data)
