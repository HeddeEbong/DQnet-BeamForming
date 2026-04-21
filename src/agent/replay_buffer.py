"""
Experience replay buffer for off-policy DQN training.

A circular deque stores (s, a, r, s', done) tuples.  Random mini-batch
sampling breaks temporal correlation between consecutive transitions,
which is required for stable stochastic gradient descent on Q-values.

Buffer size trade-off
─────────────────────
• Too small → recent data only; catastrophic forgetting of early experience.
• Too large → stale transitions from an early policy dominate; slow learning.
• 10 k – 50 k is typical for low-dimensional control tasks (this project).

Reference: Mnih et al., "Human-level control through deep reinforcement
learning", Nature 2015.  https://www.nature.com/articles/nature14236
"""

from collections import deque
import random
import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-capacity experience replay memory.

    Args:
        capacity: Maximum number of transitions to store.
        seed:     Random seed for reproducible sampling.
    """

    def __init__(self, capacity: int = 50_000, seed: int | None = None) -> None:
        self._buffer: deque = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    # ─── Public API ───────────────────────────────────────────────────────────

    def push(
        self,
        state     : np.ndarray,
        action    : int,
        reward    : float,
        next_state: np.ndarray,
        done      : bool,
    ) -> None:
        """Store a single transition."""
        self._buffer.append((
            state.astype(np.float32),
            int(action),
            float(reward),
            next_state.astype(np.float32),
            float(done),
        ))

    def sample(
        self,
        batch_size: int,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch.

        Args:
            batch_size: Number of transitions to sample.
            device:     Target torch device.

        Returns:
            (states, actions, rewards, next_states, dones) — all as tensors.
        """
        if len(self._buffer) < batch_size:
            raise ValueError(
                f"Buffer has {len(self._buffer)} transitions but batch_size={batch_size}."
            )

        batch = self._rng.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        to = {"device": device} if device else {}
        return (
            torch.tensor(np.array(states),      dtype=torch.float32, **to),
            torch.tensor(np.array(actions),     dtype=torch.long,    **to),
            torch.tensor(np.array(rewards),     dtype=torch.float32, **to),
            torch.tensor(np.array(next_states), dtype=torch.float32, **to),
            torch.tensor(np.array(dones),       dtype=torch.float32, **to),
        )

    def __len__(self) -> int:
        return len(self._buffer)

    def is_ready(self, min_size: int) -> bool:
        """Return True when the buffer holds at least min_size transitions."""
        return len(self._buffer) >= min_size
