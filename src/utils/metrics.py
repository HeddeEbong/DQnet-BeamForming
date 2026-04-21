"""
Link-budget and information-theoretic metrics for mmWave beam management.
"""

import math
import numpy as np


# ─── Unit conversions ─────────────────────────────────────────────────────────

def db_to_linear(db: float) -> float:
    return 10.0 ** (db / 10.0)


def linear_to_db(linear: float) -> float:
    if linear <= 0:
        return -np.inf
    return 10.0 * math.log10(linear)


def dbm_to_watts(dbm: float) -> float:
    return 10.0 ** ((dbm - 30.0) / 10.0)


def watts_to_dbm(watts: float) -> float:
    return 10.0 * math.log10(max(watts, 1e-30)) + 30.0


# ─── Noise power ──────────────────────────────────────────────────────────────

def noise_power_dbm(bandwidth_hz: float, noise_figure_db: float = 0.0) -> float:
    """
    Total noise power at receiver input:
        N = kTB + NF  [dBm]

    Args:
        bandwidth_hz:   System bandwidth B (Hz).
        noise_figure_db: Receiver noise figure NF (dB).

    Returns:
        Noise power in dBm.
    """
    # Thermal noise floor at 290 K
    thermal_dbm = -174.0 + 10.0 * math.log10(bandwidth_hz)
    return thermal_dbm + noise_figure_db


# ─── SINR and capacity ────────────────────────────────────────────────────────

def compute_sinr_db(
    rx_power_dbm: float,
    noise_power_dbm: float,
    interference_dbm: float = -np.inf,
) -> float:
    """
    SINR (dB) = P_rx − 10·log₁₀(I + N).

    For the single-UE simulation interference defaults to −∞ (no ICI).
    """
    signal_w  = dbm_to_watts(rx_power_dbm)
    noise_w   = dbm_to_watts(noise_power_dbm)
    interf_w  = dbm_to_watts(interference_dbm) if interference_dbm > -np.inf else 0.0
    sinr_lin  = signal_w / (noise_w + interf_w + 1e-30)
    return linear_to_db(sinr_lin)


def sinr_to_spectral_efficiency(sinr_db: float) -> float:
    """
    Shannon capacity lower bound:  SE = log₂(1 + SINR)  [bits/s/Hz].

    Negative SINR values (below 0 dB) are valid and return SE < 1 bit/s/Hz.
    """
    sinr_lin = db_to_linear(sinr_db)
    return math.log2(1.0 + max(sinr_lin, 0.0))


def throughput_mbps(sinr_db: float, bandwidth_hz: float) -> float:
    """Shannon throughput in Mbps."""
    return sinr_to_spectral_efficiency(sinr_db) * bandwidth_hz / 1e6


# ─── Reward construction ──────────────────────────────────────────────────────

def compute_reward(
    sinr_db: float,
    action: int,
    alpha: float = 0.7,
    beta: float = 0.2,
    overhead_costs: tuple[float, float, float] = (0.0, 0.05, 1.0),
    sinr_min_db: float = -10.0,
    sinr_max_db: float = 30.0,
    bandwidth_hz: float = 400e6,
) -> float:
    """
    Multi-objective reward:  R = α · SE_norm − β · overhead

    SE_norm is the spectral efficiency normalised to [0, 1] using the
    [sinr_min_db, sinr_max_db] window, so that reward components are
    on the same scale and α / β can be compared directly.

    Args:
        sinr_db:       Received SINR in dB.
        action:        0=Keep, 1=Predict, 2=Search.
        alpha:         SE weight (throughput term).
        beta:          Overhead penalty weight.
        overhead_costs: (overhead_keep, overhead_predict, overhead_search).
        sinr_min_db:   Normalisation lower bound.
        sinr_max_db:   Normalisation upper bound.
        bandwidth_hz:  Channel bandwidth (not used for normalised SE, kept for reference).

    Returns:
        Scalar reward R.
    """
    se_max = sinr_to_spectral_efficiency(sinr_max_db)
    se_min = sinr_to_spectral_efficiency(sinr_min_db)
    se     = sinr_to_spectral_efficiency(sinr_db)
    se_norm = (se - se_min) / (se_max - se_min + 1e-8)
    se_norm = float(np.clip(se_norm, 0.0, 1.0))

    overhead = overhead_costs[action]
    return alpha * se_norm - beta * overhead


# ─── Normalisation helpers (for state vector) ─────────────────────────────────

def normalise_sinr(sinr_db: float, sinr_min: float = -10.0, sinr_max: float = 30.0) -> float:
    return float(np.clip((sinr_db - sinr_min) / (sinr_max - sinr_min), 0.0, 1.0))


def normalise_beam_index(beam_idx: int, n_beams: int) -> float:
    return beam_idx / max(n_beams - 1, 1)


def normalise_velocity(velocity: float, v_max: float = 10.0) -> float:
    return float(np.clip(velocity / v_max, 0.0, 1.0))


def normalise_search_counter(counter: int, counter_max: int = 20) -> float:
    return float(np.clip(counter / counter_max, 0.0, 1.0))
