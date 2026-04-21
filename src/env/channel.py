"""
mmWave clustered geometric channel model — 3GPP TR 38.901, NLOS UMi @ 28 GHz.

Model summary
─────────────
The channel vector h ∈ ℂᴺ is the superposition of C clusters, each containing
R intra-cluster rays:

    h = ∑ᶜ ∑ᵣ √(Pᶜᵣ) · e^{jφᶜᵣ} · a(θᶜᵣ)

where
    Pᶜᵣ   ray power (cluster power split equally across R rays)
    φᶜᵣ   uniform random phase ∈ [0, 2π)
    θᶜᵣ   azimuth angle of arrival (Laplacian intra-cluster spread)
    a(θ)  ULA steering vector (see codebook.py)

Cluster count is Poisson-drawn with mean NUM_CLUSTERS.
Cluster mean angles are drawn uniformly from [-π/2, π/2].
Cluster powers follow exponential power delay profile with the RMS delay spread.
Path loss uses the 3GPP floating-intercept model (Table 7.4.1-1, NLOS UMi).

References
──────────
• 3GPP TR 38.901 v17.0.0 — "Study on channel model for frequencies from 0.5
  to 100 GHz", Section 7.4 (Table 7.4.1-1, UMi-Street Canyon NLOS).
• Akdeniz et al., "Millimeter Wave Channel Modeling and Cellular Capacity
  Evaluation", IEEE JSAC 2014.  https://arxiv.org/pdf/1312.4921
"""

import numpy as np

from src.utils.codebook import steering_vector


class MmWaveChannel:
    """
    Single-link mmWave channel from a fixed BS to a mobile UE.

    The channel is regenerated each time step via ``update(ue_position)``,
    which calls ``generate_channel`` internally.  The returned channel vector
    can be used by the environment to compute beam gains and SINR.
    """

    def __init__(
        self,
        n_antennas: int,
        carrier_freq_hz: float,
        bandwidth_hz: float,
        tx_power_dbm: float,
        noise_figure_db: float,
        pl_intercept_db: float,
        pl_exponent: float,
        shadow_std_db: float,
        n_clusters: int,
        rays_per_cluster: int,
        az_spread_deg: float,
        rms_delay_spread_s: float,
        bs_position: tuple[float, float],
        seed: int | None = None,
    ) -> None:
        self.n_antennas         = n_antennas
        self.carrier_freq_hz    = carrier_freq_hz
        self.bandwidth_hz       = bandwidth_hz
        self.tx_power_dbm       = tx_power_dbm
        self.noise_figure_db    = noise_figure_db
        self.pl_intercept_db    = pl_intercept_db
        self.pl_exponent        = pl_exponent
        self.shadow_std_db      = shadow_std_db
        self.n_clusters_mean    = n_clusters
        self.rays_per_cluster   = rays_per_cluster
        self.az_spread_rad      = np.deg2rad(az_spread_deg)
        self.rms_delay_spread   = rms_delay_spread_s
        self.bs_position        = np.array(bs_position, dtype=float)
        self.wavelength         = 3e8 / carrier_freq_hz
        self.d_over_lambda      = 0.5  # λ/2 element spacing

        self.rng = np.random.default_rng(seed)

        # Persistent shadow fading term (refreshed per episode)
        self._shadow_db: float = 0.0
        # Cached channel vector (updated each step)
        self._h: np.ndarray = np.zeros(n_antennas, dtype=complex)

    # ─── Public API ───────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Resample the shadow fading term (call at episode start)."""
        self._shadow_db = float(self.rng.normal(0.0, self.shadow_std_db))

    def update(self, ue_position: tuple[float, float]) -> np.ndarray:
        """
        Generate a new channel realisation for the given UE position.

        Args:
            ue_position: (x, y) UE coordinates in metres.

        Returns:
            Complex channel vector h of shape (N,).
        """
        self._h = self._generate_channel(np.array(ue_position, dtype=float))
        return self._h.copy()

    @property
    def channel(self) -> np.ndarray:
        """Most recent channel vector (read-only copy)."""
        return self._h.copy()

    def path_loss_db(self, distance_m: float) -> float:
        """
        Floating-intercept path-loss model (3GPP TR 38.901, NLOS UMi):
            PL(d) = A + B·10·log₁₀(d) + χ_σ  [dB]

        where χ_σ is log-normal shadow fading (reused within an episode).
        """
        d = max(distance_m, 1.0)
        return (
            self.pl_intercept_db
            + 10.0 * self.pl_exponent * np.log10(d)
            + self._shadow_db
        )

    def noise_power_dbm(self) -> float:
        """Receiver noise power = kTB + NF  [dBm]."""
        thermal_dbm = -174.0 + 10.0 * np.log10(self.bandwidth_hz)
        return thermal_dbm + self.noise_figure_db

    # ─── Internal channel generation ──────────────────────────────────────────

    def _generate_channel(self, ue_pos: np.ndarray) -> np.ndarray:
        """
        Realise the clustered channel vector h ∈ ℂᴺ.

        Cluster count is Poisson-drawn; cluster mean angles are uniform on
        (-π/2, π/2); intra-cluster ray angles follow a Laplacian distribution
        with scale = az_spread / √2 (matching the RMS angular spread definition).
        Cluster powers decay exponentially with their delay index to mimic the
        3GPP exponential power delay profile.
        """
        distance = float(np.linalg.norm(ue_pos - self.bs_position))
        pl_db    = self.path_loss_db(distance)
        pl_lin   = 10.0 ** (-pl_db / 10.0)

        # Number of clusters (minimum 1)
        n_clusters = max(1, self.rng.poisson(self.n_clusters_mean))

        h = np.zeros(self.n_antennas, dtype=complex)
        total_power = 0.0

        for c in range(n_clusters):
            # Exponential cluster power: Pᶜ ∝ exp(−c · T_rms)
            # (use index c as a proxy for delay — clusters are ordered by power)
            cluster_delay_norm = c / max(n_clusters - 1, 1)
            cluster_power = np.exp(-cluster_delay_norm * 3.0)  # decay factor 3 → ~5% at last cluster

            # Cluster mean azimuth angle (uniform field-of-view)
            az_cluster_mean = self.rng.uniform(-np.pi / 2, np.pi / 2)

            for _ in range(self.rays_per_cluster):
                # Intra-cluster angle: Laplacian spread (σ = az_spread_rad / √2)
                az = az_cluster_mean + self.rng.laplace(
                    0.0, self.az_spread_rad / np.sqrt(2)
                )
                az = float(np.clip(az, -np.pi / 2, np.pi / 2))

                # Random initial phase
                phase = self.rng.uniform(0.0, 2.0 * np.pi)

                # Steering vector for this ray
                a = steering_vector(az, self.n_antennas, self.d_over_lambda)

                # Ray contribution (equal power split across R rays per cluster)
                ray_amp = np.sqrt(cluster_power / self.rays_per_cluster)
                h += ray_amp * np.exp(1j * phase) * a

                total_power += cluster_power / self.rays_per_cluster

        # Normalise channel so that E[‖h‖²] = N, then apply path loss
        if total_power > 0:
            h *= np.sqrt(self.n_antennas / total_power)
        h *= np.sqrt(pl_lin)

        return h
