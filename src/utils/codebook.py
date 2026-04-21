"""
DFT-based beamforming codebook for a Uniform Linear Array (ULA).

Steering vector for a ULA with N elements and λ/2 spacing:

    a(θ) = (1/√N) · [1, e^{jπsin(θ)}, e^{j2πsin(θ)}, …, e^{j(N-1)πsin(θ)}]ᵀ

The DFT codebook uniformly tiles sin(θ) ∈ [-1, 1] with N orthogonal beams:

    θᵢ = arcsin(-1 + 2i/N),  i = 0, 1, …, N-1

This gives the minimum beamwidth without grating lobes (Nyquist spatial sampling).
"""

import numpy as np


def steering_vector(angle_rad: float, n_antennas: int, d_over_lambda: float = 0.5) -> np.ndarray:
    """
    Compute the normalised steering vector for a ULA.

    Args:
        angle_rad:    Physical angle of arrival / departure (radians).
        n_antennas:   Number of antenna elements N.
        d_over_lambda: Normalised element spacing d/λ (default 0.5 for λ/2).

    Returns:
        Complex array of shape (N,), unit-normalised.
    """
    n = np.arange(n_antennas)
    phase = 2 * np.pi * d_over_lambda * np.sin(angle_rad) * n
    return np.exp(1j * phase) / np.sqrt(n_antennas)


def generate_dft_codebook(n_antennas: int, n_beams: int | None = None,
                          d_over_lambda: float = 0.5) -> np.ndarray:
    """
    Generate a DFT beamforming codebook for a ULA.

    The codebook uniformly covers sin(θ) ∈ [-1, 1].  When n_beams == n_antennas
    the columns are orthonormal (unitary DFT matrix).

    Args:
        n_antennas:   Number of BS antenna elements (e.g. 32 or 64).
        n_beams:      Codebook size M (defaults to n_antennas).
        d_over_lambda: Normalised element spacing (default 0.5).

    Returns:
        Complex matrix W of shape (n_antennas, n_beams).
        Column w[:, i] is the i-th normalised beamforming vector.

    Example:
        >>> W = generate_dft_codebook(32)   # 32×32 orthonormal codebook
        >>> W = generate_dft_codebook(32, 64)  # over-sampled: 32 antennas, 64 beams
    """
    if n_beams is None:
        n_beams = n_antennas

    codebook = np.zeros((n_antennas, n_beams), dtype=complex)
    for i in range(n_beams):
        # Uniform grid in sine space: u ∈ [-1, 1]
        u = -1.0 + (2.0 * i + 1.0) / n_beams        # centred DFT grid
        # Clamp to [-1+eps, 1-eps] to stay within valid arcsin domain
        u = float(np.clip(u, -1.0 + 1e-9, 1.0 - 1e-9))
        theta = np.arcsin(u)
        codebook[:, i] = steering_vector(theta, n_antennas, d_over_lambda)

    return codebook


def beam_index_to_angle(beam_idx: int, n_beams: int) -> float:
    """Return the physical steering angle (rad) for a given codebook index."""
    u = -1.0 + (2.0 * beam_idx + 1.0) / n_beams
    u = float(np.clip(u, -1.0 + 1e-9, 1.0 - 1e-9))
    return float(np.arcsin(u))


def best_beam(channel_vector: np.ndarray, codebook: np.ndarray) -> tuple[int, float]:
    """
    Exhaustive Beam Search (EBS): find the codebook beam yielding maximum received power.

    Args:
        channel_vector: Complex channel vector h of shape (N,).
        codebook:       Codebook matrix W of shape (N, M).

    Returns:
        (best_beam_idx, received_power_linear)  where power = |wᴴh|²
    """
    powers = np.abs(codebook.conj().T @ channel_vector) ** 2  # shape (M,)
    idx = int(np.argmax(powers))
    return idx, float(powers[idx])
