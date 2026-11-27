"""
Spatially consistent mmWave channel for a single BS–UE link at 28 GHz (v2).

Model summary
─────────────
The downlink channel h ∈ ℂᴺ from an N-element ULA to a single-antenna UE is

    h = √N · Σ_p  g_p · a(φ_p),

with one direct path (p = 0) and C single-bounce clusters of R rays each.

* Direct path: departure angle φ₀ is the true geometric angle from the BS to
  the UE.  Its power follows the 3GPP TR 38.901 UMi-Street-Canyon LOS
  path-loss model when the episode is LOS (probability P_LOS(d) from
  Table 7.4.2-1), otherwise the NLOS model.  When LOS, a two-state Markov
  blockage process attenuates it by BLOCK_LOSS_DB.
* Clusters: C scatterers are placed uniformly in the area at the start of each
  episode and stay fixed.  The BS-side departure angle of cluster c is the
  angle from the BS to its scatterer (so it does not move with the UE); its
  power follows the NLOS path-loss model evaluated at the BS→scatterer→UE
  path length plus a per-cluster excess loss.  Intra-cluster ray offsets are
  Laplacian with the 3GPP UMi cluster ASD and fixed for the episode.
* Small-scale fading: each ray carries a phase that is advanced every slot
  by 2π/λ · (Δp · u_r), where Δp is the UE displacement and u_r a fixed
  arrival direction at the UE (isotropic scattering).  The direct-path phase
  follows its exact path length.  This gives Doppler-consistent fast fading.
* Large-scale shadowing is drawn once per episode.

This is a geometry-based stochastic model with 3GPP TR 38.901 parameters,
not a full implementation of the 38.901 procedure.
"""

import numpy as np

import config as _cfg


def steering_matrix(angles: np.ndarray, n_antennas: int) -> np.ndarray:
    """Unit-norm ULA steering vectors (λ/2 spacing) as columns, shape (N, P)."""
    n = np.arange(n_antennas)[:, None]
    return np.exp(1j * np.pi * n * np.sin(angles)[None, :]) / np.sqrt(n_antennas)


def pl_los_db(d3d: float, fc_ghz: float) -> float:
    return 32.4 + 21.0 * np.log10(d3d) + 20.0 * np.log10(fc_ghz)


def pl_nlos_db(d3d: float, fc_ghz: float, h_ut: float = 1.5) -> float:
    nlos = 22.4 + 35.3 * np.log10(d3d) + 21.3 * np.log10(fc_ghz) - 0.3 * (h_ut - 1.5)
    return max(nlos, pl_los_db(d3d, fc_ghz))


def p_los_umi(d2d: float) -> float:
    """3GPP TR 38.901 Table 7.4.2-1, UMi-Street-Canyon LOS probability."""
    if d2d <= 18.0:
        return 1.0
    return 18.0 / d2d + np.exp(-d2d / 36.0) * (1.0 - 18.0 / d2d)


class MmWaveChannel:
    """
    Args:
        cfgp: config proxy exposing the attributes of ``config.py``.
        seed: RNG seed (episode-level randomness is drawn in ``reset``).
    """

    def __init__(self, cfgp=_cfg, seed: int | None = None) -> None:
        self.c = cfgp
        self.N = cfgp.NUM_ANTENNAS
        self.fc_ghz = cfgp.CARRIER_FREQ_HZ / 1e9
        self.lam = 3e8 / cfgp.CARRIER_FREQ_HZ
        self.bs = np.array(cfgp.BS_POSITION, dtype=float)
        self.dh = cfgp.BS_HEIGHT_M - cfgp.UE_HEIGHT_M
        self.rng = np.random.default_rng(seed)
        self.dt = cfgp.SIM_TIMESTEP_S

        self.blocked = False
        self.los = True
        self._h = np.zeros(self.N, dtype=complex)

    # ─── helpers ──────────────────────────────────────────────────────────────

    def _angle_from_bs(self, p: np.ndarray) -> float:
        d = p - self.bs
        return float(np.arctan2(d[1], max(d[0], 1e-3)))

    def _d3d(self, d2d: float) -> float:
        return float(np.sqrt(d2d ** 2 + self.dh ** 2))

    def noise_power_dbm(self) -> float:
        return -174.0 + 10.0 * np.log10(self.c.BANDWIDTH_HZ) + self.c.NOISE_FIGURE_DB

    # ─── episode / slot API ───────────────────────────────────────────────────

    def reset(self, ue_pos) -> np.ndarray:
        c, rng = self.c, self.rng
        ue_pos = np.asarray(ue_pos, dtype=float)
        d0 = float(np.linalg.norm(ue_pos - self.bs))

        self.los = bool(rng.random() < p_los_umi(d0))
        self.blocked = False
        self.shadow_db = float(rng.normal(
            0.0, c.SHADOW_STD_LOS_DB if self.los else c.SHADOW_STD_NLOS_DB))

        C, R = c.NUM_CLUSTERS, c.RAYS_PER_CLUSTER
        self.scat = rng.uniform([10.0, 0.0], [c.AREA_X_M, c.AREA_Y_M], size=(C, 2))
        self.cl_angle = np.array([self._angle_from_bs(s) for s in self.scat])
        self.cl_extra_db = rng.uniform(*c.CLUSTER_EXTRA_LOSS_DB, size=C)
        asd = np.deg2rad(c.CLUSTER_ASD_DEG)
        self.ray_off = rng.laplace(0.0, asd / np.sqrt(2.0), size=(C, R))
        psi = rng.uniform(0.0, 2 * np.pi, size=(C, R))
        self.ray_u = np.stack([np.cos(psi), np.sin(psi)], axis=-1)   # arrival dir. at UE
        self.ray_phase = rng.uniform(0.0, 2 * np.pi, size=(C, R))
        self.direct_phase0 = rng.uniform(0.0, 2 * np.pi)

        self._prev_pos = ue_pos.copy()
        return self._build(ue_pos)

    def step(self, ue_pos, speed: float) -> np.ndarray:
        c, rng = self.c, self.rng
        ue_pos = np.asarray(ue_pos, dtype=float)

        # Blockage process (only meaningful for an LOS direct path)
        lam_b = c.BLOCK_RATE_BASE + c.BLOCK_RATE_PER_MPS * speed
        if self.blocked:
            if rng.random() < 1.0 - np.exp(-self.dt / c.BLOCK_MEAN_DUR_S):
                self.blocked = False
        elif rng.random() < 1.0 - np.exp(-lam_b * self.dt):
            self.blocked = True

        # Doppler phase rotation of the scattered rays
        dp = ue_pos - self._prev_pos
        self.ray_phase += 2 * np.pi / self.lam * (self.ray_u @ dp)
        self._prev_pos = ue_pos.copy()
        return self._build(ue_pos)

    def _build(self, ue_pos: np.ndarray) -> np.ndarray:
        c = self.c
        d2d = max(float(np.linalg.norm(ue_pos - self.bs)), 1.0)
        d3d = self._d3d(d2d)

        # Direct path
        if self.los:
            pl0 = pl_los_db(d3d, self.fc_ghz) + (c.BLOCK_LOSS_DB if self.blocked else 0.0)
        else:
            pl0 = pl_nlos_db(d3d, self.fc_ghz)
        pl0 += self.shadow_db
        g0 = 10 ** (-pl0 / 20.0) * np.exp(1j * (self.direct_phase0 - 2 * np.pi * d3d / self.lam))
        phi0 = self._angle_from_bs(ue_pos)

        # Clusters
        L = (np.linalg.norm(self.scat - self.bs, axis=1)
             + np.linalg.norm(self.scat - ue_pos, axis=1))
        d3 = np.sqrt(L ** 2 + self.dh ** 2)
        lf = np.log10(self.fc_ghz)
        pl_c = np.maximum(22.4 + 35.3 * np.log10(d3) + 21.3 * lf,
                          32.4 + 21.0 * np.log10(d3) + 20.0 * lf)
        pl_c += self.cl_extra_db + self.shadow_db
        amp_c = 10 ** (-pl_c / 20.0) / np.sqrt(c.RAYS_PER_CLUSTER)
        g_r = amp_c[:, None] * np.exp(1j * self.ray_phase)
        phi_r = np.clip(self.cl_angle[:, None] + self.ray_off, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3)

        angles = np.concatenate([[phi0], phi_r.ravel()])
        gains = np.concatenate([[g0], g_r.ravel()])
        self._h = np.sqrt(self.N) * steering_matrix(angles, self.N) @ gains
        self.direct_angle = phi0
        return self._h

    @property
    def channel(self) -> np.ndarray:
        return self._h
