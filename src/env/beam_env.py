"""
Gymnasium-compatible beam-management MDP (v2).

Slot t (20 ms):  UE moves → channel evolves → controller picks a beam-management
action → serving SNR is measured (CQI report, no extra overhead).

Actions
───────
  0  Keep     keep serving beam                                 o = 0
  1  Predict  pick beam nearest to the angle of a GNSS-reported,
              velocity-extrapolated UE position                 o = 0.05
  2  Search   exhaustive N-beam sweep (EBS)                     o = 1
  3  Hier     two-stage hierarchical sweep (baseline only)      o = (W+K)/N

State  s_t ∈ ℝ⁶
───────────────
  [ SNR_norm, beam_norm, speed_norm, slots_since_search_norm,
    SNR_drop_since_last_search_norm, ΔSNR_norm ]

Reward   r_t = α·SE_norm(SNR_t) − β·o(a_t)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.env.channel import MmWaveChannel, steering_matrix
from src.env.mobility import GaussMarkovMobility
from src.utils.codebook import generate_dft_codebook, beam_index_to_angle
from src.utils.metrics import compute_reward, normalise_sinr, sinr_to_spectral_efficiency
import config as cfg

KEEP, PREDICT, SEARCH, HIER = 0, 1, 2, 3


class BeamManagementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config_override: dict | None = None, seed: int | None = None) -> None:
        super().__init__()
        self._cfg = c = _ConfigProxy(config_override)
        _seed = seed if seed is not None else c.SEED

        self.N = c.NUM_ANTENNAS
        self.n_beams = c.NUM_BEAMS
        self.codebook = generate_dft_codebook(self.N, self.n_beams)
        self.beam_sines = np.array([np.sin(beam_index_to_angle(i, self.n_beams))
                                    for i in range(self.n_beams)])
        # Hierarchical stage-1 codebook: DFT beams on an (N/W)-element sub-array
        W = c.HIER_NUM_WIDE
        sub = self.N // W
        u_wide = -1.0 + (2.0 * np.arange(W) + 1.0) / W
        wide = np.zeros((self.N, W), dtype=complex)
        wide[:sub, :] = steering_matrix(np.arcsin(u_wide), sub)
        self.wide_codebook = wide
        self.narrow_per_wide = self.n_beams // W

        self.overhead = {KEEP: c.OVERHEAD_KEEP, PREDICT: c.OVERHEAD_PREDICT,
                         SEARCH: c.OVERHEAD_SEARCH, HIER: c.OVERHEAD_HIER}

        self.channel = MmWaveChannel(c, seed=_seed)
        self.mobility = GaussMarkovMobility(
            alpha=c.GM_ALPHA ** c.SIM_TIMESTEP_S,
            mean_velocity=c.GM_MEAN_VELOCITY, sigma_velocity=c.GM_SIGMA_VELOCITY,
            mean_direction=0.0, sigma_direction=c.GM_SIGMA_DIRECTION,
            timestep=c.SIM_TIMESTEP_S, area_x=c.AREA_X_M, area_y=c.AREA_Y_M,
            seed=_seed + 1,
        )
        self._side_rng = np.random.default_rng(_seed + 2)   # GNSS errors

        self.observation_space = spaces.Box(-1.0, 1.0, shape=(c.STATE_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(c.ACTION_SIZE)

        self._noise_w = 10 ** ((self.channel.noise_power_dbm() - 30.0) / 10.0)
        self._ptx_w = 10 ** ((c.TX_POWER_DBM - 30.0) / 10.0)

        self.sinr_log, self.best_log, self.action_log = [], [], []
        self.position_log, self.beam_log, self.blocked_log = [], [], []

    # ─── helpers ──────────────────────────────────────────────────────────────

    def _snr_all(self) -> np.ndarray:
        g = np.abs(self.codebook.conj().T @ self._h) ** 2
        return 10.0 * np.log10(np.maximum(self._ptx_w * g / self._noise_w, 1e-12))

    def _predict_beam(self) -> int:
        c = self._cfg
        # Report generated in the previous slot, extrapolated by one slot
        pos = np.array(self._prev_pos) + self._side_rng.normal(0, c.GNSS_POS_STD_M, 2)
        v, th = self._prev_speed, self._prev_dir
        vel = np.array([v * np.cos(th), v * np.sin(th)]) + self._side_rng.normal(0, c.GNSS_VEL_STD_MPS, 2)
        pos = pos + vel * c.SIM_TIMESTEP_S
        d = pos - np.array(c.BS_POSITION)
        phi = np.arctan2(d[1], max(d[0], 1e-3))
        return int(np.argmin(np.abs(self.beam_sines - np.sin(phi))))

    def _hier_beam(self) -> int:
        gw = np.abs(self.wide_codebook.conj().T @ self._h) ** 2
        k = int(np.argmax(gw))
        idx = np.arange(k * self.narrow_per_wide, (k + 1) * self.narrow_per_wide)
        return int(idx[np.argmax(self._snr_all_cache[idx])])

    def _obs(self) -> np.ndarray:
        c = self._cfg
        return np.array([
            normalise_sinr(self._snr, c.SINR_MIN_DB, c.SINR_MAX_DB),
            self._beam / max(self.n_beams - 1, 1),
            min(self.mobility.speed / c.SPEED_NORM_MPS, 1.0),
            min(self._ctr / c.COUNTER_NORM, 1.0),
            float(np.clip((self._ref_snr - self._snr) / c.DROP_NORM_DB, -1.0, 1.0)),
            float(np.clip((self._snr - self._prev_snr) / c.DROP_NORM_DB, -1.0, 1.0)),
        ], dtype=np.float32)

    # ─── Gym API ──────────────────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        for log in (self.sinr_log, self.best_log, self.action_log,
                    self.position_log, self.beam_log, self.blocked_log):
            log.clear()
        self._t = 0
        pos = self.mobility.reset(margin=self._cfg.UE_INIT_MARGIN_M)
        self._h = self.channel.reset(pos)
        snr_all = self._snr_all()
        self._beam = int(np.argmax(snr_all))        # initial access via full sweep
        self._snr = self._ref_snr = self._prev_snr = float(snr_all[self._beam])
        self._ctr = 0
        self._pos = pos
        return self._obs(), {"sinr_db": self._snr, "beam": self._beam}

    def step(self, action: int):
        c = self._cfg
        action = int(action)
        self._prev_pos = self._pos
        self._prev_speed, self._prev_dir = self.mobility.speed, self.mobility.direction

        self._pos = self.mobility.step()
        self._h = self.channel.step(self._pos, self.mobility.speed)
        snr_all = self._snr_all_cache = self._snr_all()
        best = int(np.argmax(snr_all))

        if action == PREDICT:
            self._beam = self._predict_beam()
            self._ctr += 1
        elif action == SEARCH:
            self._beam = best
            self._ctr = 0
        elif action == HIER:
            self._beam = self._hier_beam()
            self._ctr = 0
        else:
            self._ctr += 1

        self._prev_snr = self._snr
        self._snr = float(snr_all[self._beam])
        if action in (SEARCH, HIER):
            self._ref_snr = self._snr
        self._t += 1

        o = self.overhead[action]
        reward = compute_reward(self._snr, 0, alpha=c.REWARD_ALPHA, beta=c.REWARD_BETA,
                                overhead_costs=(o, o, o),
                                sinr_min_db=c.SINR_MIN_DB, sinr_max_db=c.SINR_MAX_DB)

        self.sinr_log.append(self._snr)
        self.best_log.append(float(snr_all[best]))
        self.action_log.append(action)
        self.position_log.append(tuple(self._pos))
        self.beam_log.append(self._beam)
        self.blocked_log.append(bool(self.channel.blocked))

        truncated = self._t >= c.MAX_EPISODE_STEPS
        info = {
            "sinr_db": self._snr, "best_sinr_db": float(snr_all[best]),
            "se": sinr_to_spectral_efficiency(self._snr),
            "best_se": sinr_to_spectral_efficiency(float(snr_all[best])),
            "overhead": o, "beam": self._beam, "best_beam": best,
            "blocked": bool(self.channel.blocked), "los": bool(self.channel.los),
        }
        return self._obs(), float(reward), False, truncated, info


class _ConfigProxy:
    """Per-instance config overrides without mutating the global module."""

    def __init__(self, overrides: dict | None) -> None:
        self._overrides = overrides or {}

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._overrides:
            return self._overrides[name]
        return getattr(cfg, name)
