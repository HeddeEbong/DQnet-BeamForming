"""
Centralized hyperparameter configuration for DQnet BeamForming.

Covers the mmWave channel (3GPP TR 38.901 UMi @ 28 GHz), Gauss-Markov
mobility, DFT codebook, MDP reward shaping, and Double-DQN training.
Change values here; do NOT scatter magic numbers through the codebase.
"""

import math

# ─── Physical constants ───────────────────────────────────────────────────────
SPEED_OF_LIGHT    = 3e8           # m/s
CARRIER_FREQ_HZ   = 28e9          # 28 GHz (mmWave)
WAVELENGTH        = SPEED_OF_LIGHT / CARRIER_FREQ_HZ   # ≈ 10.71 mm
BANDWIDTH_HZ      = 400e6         # 400 MHz (typical 5G NR mmWave allocation)

# Thermal noise floor:  N₀ = kTB  (dBm)
#   k = 1.38e-23 J/K,  T = 290 K,  B = 400 MHz
#   N₀ = -174 dBm/Hz + 10·log₁₀(400e6) ≈ -87.98 dBm
THERMAL_NOISE_DBM = -174.0 + 10.0 * math.log10(BANDWIDTH_HZ)

# ─── mmWave channel (3GPP TR 38.901 Table 7.4.1-1, NLOS UMi) ─────────────────
# Floating-intercept path-loss model:  PL(d) = A + B·log₁₀(d) + shadow [dB]
PL_INTERCEPT_DB   = 32.4          # Intercept A (dB)
PL_EXPONENT_NLOS  = 1.93          # Path-loss exponent B (NLOS UMi)
PL_EXPONENT_LOS   = 1.90          # Path-loss exponent B (LOS UMi)
SHADOW_STD_DB     = 8.2           # Log-normal shadow fading σ (dB)

# Clustered geometric channel statistics (NLOS UMi, 28 GHz)
NUM_CLUSTERS      = 4             # Mean cluster count (Poisson λ ≈ 3.4 – 5)
RAYS_PER_CLUSTER  = 20            # Intra-cluster rays (3GPP standard)
RMS_DELAY_SPREAD_S = 22e-9        # RMS delay spread (22 ns)
AZ_SPREAD_DEG     = 33.6          # RMS azimuth angular spread at BS (°)
EL_SPREAD_DEG     = 5.9           # RMS elevation angular spread (°)

TX_POWER_DBM      = 30.0          # BS transmit power (1 W = 30 dBm)
NOISE_FIGURE_DB   = 7.0           # UE receiver noise figure (dB)

# ─── ULA codebook (DFT beamforming) ──────────────────────────────────────────
NUM_ANTENNAS      = 32            # Number of BS antenna elements
NUM_BEAMS         = 32            # Codebook size  (= NUM_ANTENNAS → full DFT)
ANTENNA_SPACING   = WAVELENGTH / 2  # λ/2 element spacing ≈ 5.35 mm

# ─── Gauss-Markov mobility model (outdoor pedestrian) ────────────────────────
# v(t+1) = α·v(t) + (1-α)·v̄ + √(1-α²)·σ_v·N(0,1)
# θ(t+1) = α·θ(t) + (1-α)·θ̄ + √(1-α²)·σ_θ·N(0,1)
GM_ALPHA          = 0.85          # Memory coefficient  (0=random walk, 1=const-velocity)
GM_MEAN_VELOCITY  = 2.0           # Mean UE speed (m/s)
GM_SIGMA_VELOCITY = 0.5           # Speed std-dev (m/s)
GM_MEAN_DIRECTION = 0.0           # Mean heading (rad, 0 = East / +x axis)
GM_SIGMA_DIRECTION = 0.3          # Direction std-dev (rad)
SIM_TIMESTEP_S    = 0.5           # Slot duration / time-step length (s)

# Simulation area and BS placement
AREA_X_M          = 200.0         # Area width  (m)
AREA_Y_M          = 200.0         # Area height (m)
BS_POSITION       = (100.0, 100.0)  # Base-station at centre
UE_INIT_MARGIN_M  = 10.0          # Minimum UE start distance from edges

# ─── MDP environment ─────────────────────────────────────────────────────────
STATE_SIZE        = 4             # [SINR_norm, beam_idx_norm, velocity_norm, search_ctr_norm]
ACTION_SIZE       = 3             # 0 = Keep, 1 = Predict, 2 = Search (EBS)
MAX_EPISODE_STEPS = 200           # Horizon per training episode

# SINR normalisation window for the state vector
SINR_MIN_DB       = -10.0         # Lower clip (→ maps to 0.0)
SINR_MAX_DB       = 30.0          # Upper clip (→ maps to 1.0)

# Multi-objective reward: R = α·SE − β·overhead
REWARD_ALPHA      = 0.7           # Spectral-efficiency (SE) weight
REWARD_BETA       = 0.2           # Signalling-overhead penalty weight

# Per-action normalised overhead cost (relative to full EBS = 1.0)
OVERHEAD_KEEP     = 0.00          # No feedback / pilot overhead
OVERHEAD_PREDICT  = 0.05          # Reduced-CSI feedback (5 % of EBS)
OVERHEAD_SEARCH   = 1.00          # Exhaustive Beam Search (EBS) baseline

# ─── Double-DQN agent ────────────────────────────────────────────────────────
HIDDEN_SIZES      = [128, 128]    # MLP hidden-layer sizes
LEARNING_RATE     = 1e-3          # Adam learning rate
GAMMA             = 0.99          # Discount factor γ
SOFT_UPDATE_TAU   = 1e-3          # Polyak averaging coefficient τ (soft target update)
GRAD_CLIP_NORM    = 10.0          # Gradient L₂-norm clip threshold

# ─── Training loop ────────────────────────────────────────────────────────────
REPLAY_BUFFER_SIZE = 50_000       # Replay memory capacity
BATCH_SIZE         = 32           # Mini-batch size for gradient updates
WARMUP_STEPS       = 1_000        # Random steps before first gradient step
NUM_EPISODES       = 600          # Total training episodes

# ε-greedy linear annealing:  ε = max(EPS_END, EPS_START − step/EPS_DECAY_STEPS)
EPS_START          = 1.0
EPS_END            = 0.05
EPS_DECAY_STEPS    = 300_000

EVAL_EVERY_EPISODES = 50          # Evaluation interval (episodes)
EVAL_EPISODES       = 10          # Episodes per evaluation block
SEED                = 42          # Global random seed

# ─── Logging / checkpointing ──────────────────────────────────────────────────
LOG_DIR            = "runs"       # TensorBoard log directory
CHECKPOINT_DIR     = "checkpoints"
SAVE_EVERY_EPISODES = 100
