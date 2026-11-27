"""
Gauss-Markov mobility model for UE trajectory simulation.

The model captures temporal correlation in velocity and heading, ranging
from a random walk (α → 0) to nearly constant velocity (α → 1):

    v(t+1) = α·v(t) + (1−α)·v̄ + √(1−α²)·σᵥ·ε_v
    θ(t+1) = α·θ(t) + (1−α)·θ̄ + √(1−α²)·σ_θ·ε_θ

where ε ~ N(0,1) are i.i.d. Gaussian innovations.

Position update (Euler step):
    x(t+1) = x(t) + v(t+1)·Δt·cos(θ(t+1))
    y(t+1) = y(t) + v(t+1)·Δt·sin(θ(t+1))

Soft boundary reflection: if the UE leaves the simulation area, the heading
is reflected and position is clamped to remain within bounds.

References
──────────
• Liang & Haas, "Predictive Distance-Based Mobility Management for PCS
  Networks", IEEE/ACM Trans. Networking, 2003.
• Bai & Heath, "Analysis of Self-Body Blocking Effects in mmWave Cellular
  Networks", Asilomar 2014.
• ns-3 GaussMarkovMobilityModel documentation:
  https://www.nsnam.org/docs/release/3.28/doxygen/classns3_1_1_gauss_markov_mobility_model.html
"""

import numpy as np


class GaussMarkovMobility:
    """
    Gauss-Markov mobility model with soft boundary reflection.

    Args:
        alpha:           Memory coefficient ∈ [0, 1].
        mean_velocity:   Mean speed v̄ (m/s).
        sigma_velocity:  Speed standard deviation σᵥ (m/s).
        mean_direction:  Mean heading θ̄ (rad).
        sigma_direction: Heading standard deviation σ_θ (rad).
        timestep:        Time slot duration Δt (s).
        area_x:          Simulation area width (m).
        area_y:          Simulation area height (m).
        seed:            RNG seed.
    """

    def __init__(
        self,
        alpha: float,
        mean_velocity: float,
        sigma_velocity: float,
        mean_direction: float,
        sigma_direction: float,
        timestep: float,
        area_x: float,
        area_y: float,
        seed: int | None = None,
    ) -> None:
        self.alpha           = alpha
        self.mean_velocity   = mean_velocity
        self.sigma_velocity  = sigma_velocity
        self.mean_direction  = mean_direction
        self.sigma_direction = sigma_direction
        self.timestep        = timestep
        self.area_x          = area_x
        self.area_y          = area_y
        self.rng             = np.random.default_rng(seed)

        # State variables (initialised in reset)
        self.position : np.ndarray = np.zeros(2)
        self.velocity : float      = mean_velocity
        self.direction: float      = mean_direction

    # ─── Public API ───────────────────────────────────────────────────────────

    def reset(
        self,
        init_position: tuple[float, float] | None = None,
        margin: float = 10.0,
    ) -> tuple[float, float]:
        """
        Initialise UE position and kinematics for a new episode.

        Args:
            init_position: Fixed start (x, y) in metres, or None for random.
            margin:        Minimum distance from area boundaries when random.

        Returns:
            Initial (x, y) position.
        """
        if init_position is not None:
            self.position = np.array(init_position, dtype=float)
        else:
            self.position = self.rng.uniform(
                [margin, margin],
                [self.area_x - margin, self.area_y - margin],
            )

        self.velocity  = float(abs(self.rng.normal(self.mean_velocity, self.sigma_velocity)))
        self.direction = float(self.rng.uniform(0.0, 2.0 * np.pi))
        # Mean heading = initial heading, so the UE keeps a persistent course
        self.mean_direction = self.direction
        return tuple(self.position)

    def step(self) -> tuple[float, float]:
        """
        Advance the UE by one time step.

        Returns:
            New (x, y) position in metres.
        """
        alpha_sq_complement = np.sqrt(max(1.0 - self.alpha ** 2, 0.0))

        # Velocity update (ensure non-negative)
        v_new = (
            self.alpha * self.velocity
            + (1.0 - self.alpha) * self.mean_velocity
            + alpha_sq_complement * self.sigma_velocity * self.rng.standard_normal()
        )
        self.velocity = max(v_new, 0.0)

        # Direction update: mean reversion on the wrapped angle difference
        d_theta = (self.mean_direction - self.direction + np.pi) % (2.0 * np.pi) - np.pi
        theta_new = (
            self.direction
            + (1.0 - self.alpha) * d_theta
            + alpha_sq_complement * self.sigma_direction * self.rng.standard_normal()
        )
        self.direction = float(theta_new % (2.0 * np.pi))

        # Euler position update
        dx = self.velocity * self.timestep * np.cos(self.direction)
        dy = self.velocity * self.timestep * np.sin(self.direction)
        new_pos = self.position + np.array([dx, dy])

        # Soft boundary reflection
        reflected_pos, new_dir = self._reflect(new_pos, self.direction)
        if new_dir != self.direction:
            # After a wall reflection, the UE adopts the reflected course
            self.mean_direction = new_dir
        new_pos, self.direction = reflected_pos, new_dir
        self.position = new_pos

        return tuple(self.position)

    @property
    def speed(self) -> float:
        """Current UE speed (m/s)."""
        return self.velocity

    # ─── Boundary handling ────────────────────────────────────────────────────

    def _reflect(
        self, pos: np.ndarray, direction: float
    ) -> tuple[np.ndarray, float]:
        """
        Reflect position and heading if the UE crosses an area boundary.
        Handles corners by reflecting both components independently.
        """
        x, y = pos
        theta = direction

        if x < 0.0 or x > self.area_x:
            theta = float(np.pi - theta)
            x = float(np.clip(x, 0.0, self.area_x))

        if y < 0.0 or y > self.area_y:
            theta = float(-theta)
            y = float(np.clip(y, 0.0, self.area_y))

        theta = float(theta % (2.0 * np.pi))
        return np.array([x, y], dtype=float), theta
