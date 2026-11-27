"""
Centralized hyperparameter configuration for DQnet BeamForming (v2).

v2 corrects the v1 simulator (used in the M.Tech thesis draft):
  * 3GPP TR 38.901 UMi-Street-Canyon path loss now includes the carrier-
    frequency term 20·log10(fc[GHz]) (v1 omitted it -> SNR ~29 dB too high).
  * The channel is spatially consistent: a direct path at the true geometric
    angle plus single-bounce clusters anchored at fixed scatterer positions,
    instead of i.i.d. random cluster angles redrawn every slot.
  * Dynamic LOS blockage (two-state Markov process).
  * Slot duration 20 ms (5G NR default SSB-burst periodicity) instead of 0.5 s.
  * The Predict action uses a noisy GNSS report, not the true UE kinematics.
  * The epsilon schedule is matched to the training length.

Change values here; do NOT scatter magic numbers through the codebase.
"""

import math

# ─── Physical constants ───────────────────────────────────────────────────────
SPEED_OF_LIGHT    = 3e8
CARRIER_FREQ_HZ   = 28e9
CARRIER_FREQ_GHZ  = CARRIER_FREQ_HZ / 1e9
WAVELENGTH        = SPEED_OF_LIGHT / CARRIER_FREQ_HZ      # ≈ 10.71 mm
BANDWIDTH_HZ      = 400e6
THERMAL_NOISE_DBM = -174.0 + 10.0 * math.log10(BANDWIDTH_HZ)   # ≈ -88.0 dBm

TX_POWER_DBM      = 35.0          # BS conducted transmit power (EIRP 50 dBm with 32-elem. array)
NOISE_FIGURE_DB   = 7.0           # UE receiver noise figure

# ─── Geometry ─────────────────────────────────────────────────────────────────
# BS on the west edge of a 200 m x 200 m area, ULA along the y-axis, broadside
# pointing into the area (+x).  All UE / scatterer angles lie in (-90°, 90°).
AREA_X_M          = 200.0
AREA_Y_M          = 200.0
BS_POSITION       = (0.0, 100.0)
BS_HEIGHT_M       = 10.0          # 3GPP UMi BS height
UE_HEIGHT_M       = 1.5
UE_INIT_MARGIN_M  = 10.0

# ─── Channel (3GPP TR 38.901 UMi-Street-Canyon, Table 7.4.1-1) ───────────────
#   PL_LOS  = 32.4 + 21.0·log10(d3D) + 20.0·log10(fc)               σ = 4.0 dB
#   PL_NLOS = 22.4 + 35.3·log10(d3D) + 21.3·log10(fc) − 0.3(hUT−1.5) σ = 7.82 dB
#   PL_NLOS ← max(PL_LOS, PL_NLOS)
SHADOW_STD_LOS_DB  = 4.0
SHADOW_STD_NLOS_DB = 7.82
NUM_CLUSTERS       = 4            # single-bounce scatterers per episode
RAYS_PER_CLUSTER   = 10
CLUSTER_ASD_DEG    = 3.0          # intra-cluster angular spread at BS (Table 7.5-6, UMi)
CLUSTER_EXTRA_LOSS_DB = (0.0, 6.0)  # uniform per-cluster excess loss range

# ─── Dynamic LOS blockage (two-state Markov) ─────────────────────────────────
# Blockage onset rate  λ_b(v) = λ0 + κ·v   [events/s]
# Mean blockage duration T_b                [s]
BLOCK_RATE_BASE    = 0.2          # λ0   (/s)
BLOCK_RATE_PER_MPS = 0.1          # κ    (/m)
BLOCK_MEAN_DUR_S   = 0.3          # T_b  (s)
BLOCK_LOSS_DB      = 20.0         # human-body blockage attenuation of the direct path

# ─── ULA codebook (DFT beamforming) ──────────────────────────────────────────
NUM_ANTENNAS      = 32
NUM_BEAMS         = 32
ANTENNA_SPACING   = WAVELENGTH / 2
HIER_NUM_WIDE     = 8             # hierarchical search: stage-1 wide beams
HIER_NUM_NARROW   = 4             # narrow beams refined per wide beam

# ─── Gauss-Markov mobility ───────────────────────────────────────────────────
# Memory coefficient is specified per second and converted per slot:
#   α_slot = GM_ALPHA ** SIM_TIMESTEP_S
GM_ALPHA          = 0.85
GM_MEAN_VELOCITY  = 2.0
GM_SIGMA_VELOCITY = 0.5
GM_SIGMA_DIRECTION = 0.3
SIM_TIMESTEP_S    = 0.020         # 20 ms slot = NR default SSB-burst periodicity

# ─── Side information for the Predict action ─────────────────────────────────
GNSS_POS_STD_M    = 1.5           # per-axis GNSS position error
GNSS_VEL_STD_MPS  = 0.3           # per-axis velocity error

# ─── MDP environment ─────────────────────────────────────────────────────────
# State: [SNR_norm, beam_norm, speed_norm, slots_since_search_norm,
#         SNR_drop_since_search_norm, ΔSNR_norm]
STATE_SIZE        = 6
ACTION_SIZE       = 3             # 0 = Keep, 1 = Predict, 2 = Search (EBS)
MAX_EPISODE_STEPS = 250           # 5 s per episode
SPEED_NORM_MPS    = 20.0
COUNTER_NORM      = 50
DROP_NORM_DB      = 20.0

SINR_MIN_DB       = -10.0
SINR_MAX_DB       = 30.0
OUTAGE_SNR_DB     = 0.0

# Multi-objective reward:  r = α·SE_norm − β·o(a)
REWARD_ALPHA      = 0.7
REWARD_BETA       = 0.2

OVERHEAD_KEEP     = 0.00
OVERHEAD_PREDICT  = 0.05          # one GNSS position report
OVERHEAD_SEARCH   = 1.00          # full N-beam sweep
OVERHEAD_HIER     = (HIER_NUM_WIDE + HIER_NUM_NARROW) / NUM_BEAMS   # 0.375

# ─── Energy model (evaluation metric only; does not affect the reward) ───────
# NR FR2 SSB: 4 OFDM symbols at 120 kHz SCS (1 ms / 112 symbols) ≈ 35.7 µs.
SSB_DURATION_S    = 4 * 1e-3 / 112
# Fraction of a slot consumed by a full N-beam sweep (overhead o = 1) ≈ 0.057.
# Every action is charged rho * o of the slot, so Predict (o = 0.05) is charged
# too (conservative: its GNSS report is in reality uplink control signalling).
TRAIN_TIME_FRAC   = NUM_BEAMS * SSB_DURATION_S / SIM_TIMESTEP_S
PA_EFFICIENCY     = 0.30          # BS power-amplifier efficiency (assumption)
BS_CIRCUIT_POWER_W = 5.0          # BS RF chain + phase shifters + baseband (assumption)
UE_RX_POWER_W     = 1.0           # UE mmWave receive-chain power while measuring SSBs (assumption)

# ─── Double-DQN agent ────────────────────────────────────────────────────────
HIDDEN_SIZES      = [128, 128]
LEARNING_RATE     = 5e-4
GAMMA             = 0.95          # effective horizon ≈ 20 slots (400 ms)
SOFT_UPDATE_TAU   = 5e-3
GRAD_CLIP_NORM    = 10.0

# ─── Training loop ────────────────────────────────────────────────────────────
REPLAY_BUFFER_SIZE = 100_000
BATCH_SIZE         = 64
WARMUP_STEPS       = 2_000
NUM_EPISODES       = 300          # 75 000 environment steps
EPS_START          = 1.0
EPS_END            = 0.02
EPS_DECAY_STEPS    = 37_500       # decay over the first half of training

EVAL_EVERY_EPISODES = 25
EVAL_EPISODES       = 10
SEED                = 42

LOG_DIR            = "runs"
CHECKPOINT_DIR     = "checkpoints"
SAVE_EVERY_EPISODES = 100
