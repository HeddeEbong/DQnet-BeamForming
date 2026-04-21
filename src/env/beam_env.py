"""
Gymnasium-compatible Beam Management MDP environment.

MDP Formulation
───────────────
State  Sₜ  = [SINR_norm, beam_idx_norm, velocity_norm, search_counter_norm]  ∈ ℝ⁴

Action Aₜ ∈ {0, 1, 2}
    0 — Keep   : maintain current beam  (zero overhead)
    1 — Predict: switch to velocity-extrapolated best beam  (low overhead)
    2 — Search : Exhaustive Beam Search, always finds globally best beam  (full overhead)

Reward  Rₜ = α · SE_norm(SINRₜ) − β · overhead(Aₜ)

    SE_norm ∈ [0,1] is Shannon spectral efficiency normalised to [SINR_min, SINR_max].
    overhead ∈ {0.0, 0.05, 1.0} for actions {Keep, Predict, Search}.

The "Search counter" state feature tracks how many steps have elapsed since
the last EBS; this encourages the agent to learn adaptive re-search timing.

Beam Prediction Logic (Action 1)
─────────────────────────────────
When the UE moves, its angle of arrival at the BS changes.  The predictor
extrapolates the current UE position by one time step using the current
velocity vector and selects the codebook beam closest to the predicted AoA.
This gives the agent a low-overhead alternative to full EBS while still
allowing beam handoff.

Episode Termination
────────────────────
Episodes end after MAX_EPISODE_STEPS steps.  There is no early termination
for SINR outage; the agent is penalised through the reward signal instead.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.env.channel import MmWaveChannel
from src.env.mobility import GaussMarkovMobility
from src.utils.codebook import generate_dft_codebook, best_beam, beam_index_to_angle
from src.utils.metrics import (
    compute_reward,
    normalise_sinr,
    normalise_beam_index,
    normalise_velocity,
    normalise_search_counter,
    compute_sinr_db,
    dbm_to_watts,
    watts_to_dbm,
)
import config as cfg


class BeamManagementEnv(gym.Env):
    """
    mmWave beam management environment for DRL training.

    Compatible with the Gymnasium API (step / reset / render).

    Args:
        config_override: Optional dict of config attribute overrides,
                         e.g. {"REWARD_ALPHA": 0.9, "NUM_ANTENNAS": 64}.
                         Useful for hyperparameter sweeps.
        seed:            RNG seed (also passed to sub-modules).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_override: dict | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        # Allow per-instance config overrides without mutating the module
        self._cfg = _ConfigProxy(config_override)

        _seed = seed if seed is not None else self._cfg.SEED

        # ── Codebook ──────────────────────────────────────────────────────────
        self.codebook = generate_dft_codebook(
            self._cfg.NUM_ANTENNAS, self._cfg.NUM_BEAMS
        )
        self.n_beams = self._cfg.NUM_BEAMS

        # ── Channel model ─────────────────────────────────────────────────────
        self.channel = MmWaveChannel(
            n_antennas       = self._cfg.NUM_ANTENNAS,
            carrier_freq_hz  = self._cfg.CARRIER_FREQ_HZ,
            bandwidth_hz     = self._cfg.BANDWIDTH_HZ,
            tx_power_dbm     = self._cfg.TX_POWER_DBM,
            noise_figure_db  = self._cfg.NOISE_FIGURE_DB,
            pl_intercept_db  = self._cfg.PL_INTERCEPT_DB,
            pl_exponent      = self._cfg.PL_EXPONENT_NLOS,
            shadow_std_db    = self._cfg.SHADOW_STD_DB,
            n_clusters       = self._cfg.NUM_CLUSTERS,
            rays_per_cluster = self._cfg.RAYS_PER_CLUSTER,
            az_spread_deg    = self._cfg.AZ_SPREAD_DEG,
            rms_delay_spread_s = self._cfg.RMS_DELAY_SPREAD_S,
            bs_position      = self._cfg.BS_POSITION,
            seed             = _seed,
        )

        # ── Mobility model ────────────────────────────────────────────────────
        self.mobility = GaussMarkovMobility(
            alpha           = self._cfg.GM_ALPHA,
            mean_velocity   = self._cfg.GM_MEAN_VELOCITY,
            sigma_velocity  = self._cfg.GM_SIGMA_VELOCITY,
            mean_direction  = self._cfg.GM_MEAN_DIRECTION,
            sigma_direction = self._cfg.GM_SIGMA_DIRECTION,
            timestep        = self._cfg.SIM_TIMESTEP_S,
            area_x          = self._cfg.AREA_X_M,
            area_y          = self._cfg.AREA_Y_M,
            seed            = _seed + 1,
        )

        # ── Gym spaces ────────────────────────────────────────────────────────
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self._cfg.STATE_SIZE,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self._cfg.ACTION_SIZE)

        # Episode state (initialised in reset)
        self._step_count   : int   = 0
        self._current_beam : int   = 0
        self._sinr_db      : float = 0.0
        self._search_counter: int  = 0
        self._ue_position  : tuple = (0.0, 0.0)
        self._h            : np.ndarray = np.zeros(self._cfg.NUM_ANTENNAS, dtype=complex)

        # Noise power (fixed for the episode)
        self._noise_power_dbm: float = self.channel.noise_power_dbm()
        self._noise_power_w  : float = dbm_to_watts(self._noise_power_dbm)

        # Logging buffers (populated during rollout)
        self.sinr_log     : list[float] = []
        self.action_log   : list[int]   = []
        self.position_log : list[tuple] = []
        self.beam_log     : list[int]   = []

    # ─── Gym API ──────────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        self._step_count    = 0
        self._search_counter = 0
        self.sinr_log.clear()
        self.action_log.clear()
        self.position_log.clear()
        self.beam_log.clear()

        # Resample shadow fading for new episode
        self.channel.reset()

        # Place UE at a random position
        self._ue_position = self.mobility.reset(margin=self._cfg.UE_INIT_MARGIN_M)
        self._h = self.channel.update(self._ue_position)

        # Initialise with EBS to get a valid beam
        self._current_beam, _ = best_beam(self._h, self.codebook)
        self._sinr_db = self._compute_sinr(self._current_beam)
        self._search_counter = 0

        obs = self._build_observation()
        info = {"sinr_db": self._sinr_db, "beam": self._current_beam}
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Advance the environment by one time step.

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        # ── UE moves → new channel realisation ────────────────────────────────
        self._ue_position = self.mobility.step()
        self._h = self.channel.update(self._ue_position)

        # ── Beam selection based on action ────────────────────────────────────
        if action == 0:
            # Keep: maintain current beam (no search, no switch overhead)
            pass
        elif action == 1:
            # Predict: switch to velocity-extrapolated best beam
            self._current_beam = self._predict_beam()
            self._search_counter += 1
        else:
            # Search (EBS): find globally optimal beam
            self._current_beam, _ = best_beam(self._h, self.codebook)
            self._search_counter = 0   # reset counter after full search

        self._sinr_db = self._compute_sinr(self._current_beam)
        self._step_count += 1

        # ── Reward ────────────────────────────────────────────────────────────
        reward = compute_reward(
            sinr_db        = self._sinr_db,
            action         = action,
            alpha          = self._cfg.REWARD_ALPHA,
            beta           = self._cfg.REWARD_BETA,
            overhead_costs = (
                self._cfg.OVERHEAD_KEEP,
                self._cfg.OVERHEAD_PREDICT,
                self._cfg.OVERHEAD_SEARCH,
            ),
            sinr_min_db    = self._cfg.SINR_MIN_DB,
            sinr_max_db    = self._cfg.SINR_MAX_DB,
        )

        # ── Logging ───────────────────────────────────────────────────────────
        self.sinr_log.append(self._sinr_db)
        self.action_log.append(int(action))
        self.position_log.append(tuple(self._ue_position))
        self.beam_log.append(self._current_beam)

        obs       = self._build_observation()
        truncated = self._step_count >= self._cfg.MAX_EPISODE_STEPS
        info = {
            "sinr_db"       : self._sinr_db,
            "beam"          : self._current_beam,
            "step"          : self._step_count,
            "search_counter": self._search_counter,
        }
        return obs, float(reward), False, truncated, info

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _compute_sinr(self, beam_idx: int) -> float:
        """Compute received SINR (dB) for a given beam."""
        w = self.codebook[:, beam_idx]
        rx_power_w = (
            dbm_to_watts(self._cfg.TX_POWER_DBM)
            * float(np.abs(w.conj() @ self._h) ** 2)
        )
        sinr_lin = rx_power_w / self._noise_power_w
        return float(10.0 * np.log10(max(sinr_lin, 1e-10)))

    def _predict_beam(self) -> int:
        """
        Low-overhead beam predictor based on UE velocity extrapolation.

        Predicts the UE position one time step ahead using the current
        velocity and heading, then selects the codebook beam whose steering
        angle is closest to the predicted angle of arrival.
        """
        v  = self.mobility.speed
        th = self.mobility.direction
        dt = self._cfg.SIM_TIMESTEP_S
        bs = np.array(self._cfg.BS_POSITION)

        # Predicted UE position
        dx, dy = v * dt * np.cos(th), v * dt * np.sin(th)
        predicted_pos = np.array(self._ue_position) + np.array([dx, dy])

        # Angle of arrival from predicted position to BS
        delta = bs - predicted_pos
        predicted_aoa = float(np.arctan2(delta[1], delta[0]))
        predicted_aoa = float(np.clip(predicted_aoa, -np.pi / 2, np.pi / 2))

        # Nearest codebook beam in sine space
        beam_sines = np.array([
            np.sin(beam_index_to_angle(i, self.n_beams)) for i in range(self.n_beams)
        ])
        target_sine = np.sin(predicted_aoa)
        return int(np.argmin(np.abs(beam_sines - target_sine)))

    def _build_observation(self) -> np.ndarray:
        """Construct the normalised state vector Sₜ ∈ [0,1]⁴."""
        return np.array([
            normalise_sinr(self._sinr_db, self._cfg.SINR_MIN_DB, self._cfg.SINR_MAX_DB),
            normalise_beam_index(self._current_beam, self.n_beams),
            normalise_velocity(self.mobility.speed),
            normalise_search_counter(self._search_counter),
        ], dtype=np.float32)


# ─── Config proxy ─────────────────────────────────────────────────────────────

class _ConfigProxy:
    """
    Thin wrapper around the config module that allows per-instance overrides
    without mutating the global config namespace.
    """
    def __init__(self, overrides: dict | None) -> None:
        self._overrides = overrides or {}

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._overrides:
            return self._overrides[name]
        return getattr(cfg, name)
