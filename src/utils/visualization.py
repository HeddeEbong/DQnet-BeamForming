"""
Plotting utilities for training diagnostics and mmWave beam analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path


def plot_training_curves(
    episode_rewards: list[float],
    eval_rewards: list[float] | None = None,
    eval_interval: int = 50,
    window: int = 20,
    save_path: str | None = None,
) -> None:
    """
    Plot training reward history with a rolling-average smoother, and
    optionally the periodic evaluation returns.
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    episodes = np.arange(1, len(episode_rewards) + 1)
    ax.plot(episodes, episode_rewards, alpha=0.3, color="steelblue", label="Episode reward")

    if len(episode_rewards) >= window:
        kernel = np.ones(window) / window
        smooth = np.convolve(episode_rewards, kernel, mode="valid")
        ax.plot(
            np.arange(window, len(episode_rewards) + 1),
            smooth,
            color="steelblue",
            linewidth=2,
            label=f"Rolling mean (w={window})",
        )

    if eval_rewards:
        eval_x = np.arange(eval_interval, eval_interval * (len(eval_rewards) + 1), eval_interval)
        ax.plot(eval_x, eval_rewards, "o--", color="tomato", label="Eval return")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("DQN Training — DQnet BeamForming")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_action_distribution(
    action_log: list[int],
    save_path: str | None = None,
) -> None:
    """Bar chart of action frequencies over a training run."""
    actions = np.array(action_log)
    labels = ["Keep (0)", "Predict (1)", "Search (2)"]
    counts = [np.sum(actions == i) for i in range(3)]
    colours = ["steelblue", "mediumseagreen", "tomato"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, counts, color=colours, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Count")
    ax.set_title("Action distribution")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_beam_pattern(
    codebook: np.ndarray,
    beam_indices: list[int] | None = None,
    save_path: str | None = None,
) -> None:
    """
    Plot normalised array gain vs. angle for selected codebook beams.

    Args:
        codebook:     (N, M) complex codebook matrix.
        beam_indices: Subset of beam indices to plot (default: all).
    """
    n_antennas, n_beams = codebook.shape
    angles = np.linspace(-np.pi / 2, np.pi / 2, 360)
    n = np.arange(n_antennas)

    if beam_indices is None:
        beam_indices = list(range(n_beams))

    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = cm.viridis(np.linspace(0, 1, len(beam_indices)))

    for colour, idx in zip(cmap, beam_indices):
        w = codebook[:, idx]
        gains = np.array([
            20 * np.log10(np.abs(w.conj() @ (np.exp(1j * np.pi * np.sin(th) * n) / np.sqrt(n_antennas))) + 1e-12)
            for th in angles
        ])
        ax.plot(np.rad2deg(angles), gains, linewidth=0.8, color=colour, alpha=0.7)

    ax.set_xlabel("Angle (°)")
    ax.set_ylabel("Array gain (dB)")
    ax.set_title(f"ULA beam patterns — {n_antennas} elements, {len(beam_indices)} beams shown")
    ax.set_ylim([-40, 5])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_ue_trajectory(
    positions: list[tuple[float, float]],
    beam_log: list[int] | None = None,
    bs_position: tuple[float, float] = (100.0, 100.0),
    area: tuple[float, float] = (200.0, 200.0),
    save_path: str | None = None,
) -> None:
    """
    Scatter-plot of UE trajectory coloured by active beam index.
    """
    xs, ys = zip(*positions)
    fig, ax = plt.subplots(figsize=(6, 6))

    if beam_log:
        scatter = ax.scatter(xs, ys, c=beam_log, cmap="tab20", s=8, alpha=0.7)
        plt.colorbar(scatter, ax=ax, label="Beam index")
    else:
        ax.plot(xs, ys, "-o", markersize=3, alpha=0.6)

    ax.plot(*bs_position, "r^", markersize=12, label="Base station")
    ax.set_xlim(0, area[0])
    ax.set_ylim(0, area[1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("UE trajectory (coloured by beam index)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_sinr_history(
    sinr_log: list[float],
    save_path: str | None = None,
) -> None:
    """Time-series plot of SINR (dB) over an episode."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(sinr_log, color="darkorange", linewidth=1.2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="0 dB")
    ax.set_xlabel("Time step")
    ax.set_ylabel("SINR (dB)")
    ax.set_title("SINR over episode")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)
