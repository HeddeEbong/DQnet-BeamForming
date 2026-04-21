# DQnet BeamForming — Complete Beginner's Guide

> **Who is this for?**
> This guide assumes you know basic Python but have never worked with wireless communications, reinforcement learning, or neural networks before. Every concept is explained from scratch.

---

## Table of Contents

1. [What problem are we solving?](#1-what-problem-are-we-solving)
2. [The big idea — teach an AI to manage beams](#2-the-big-idea)
3. [Key concepts explained simply](#3-key-concepts-explained-simply)
4. [How the project is organised](#4-how-the-project-is-organised)
5. [File-by-file walkthrough](#5-file-by-file-walkthrough)
6. [How to set up and run the project](#6-how-to-set-up-and-run-the-project)
7. [What happens when you run it](#7-what-happens-when-you-run-it)
8. [Understanding the output](#8-understanding-the-output)
9. [How to tweak things](#9-how-to-tweak-things)
10. [Glossary](#10-glossary)

---

## 1. What problem are we solving?

### Imagine you are at a concert

You want to record a video on your phone. The signal is great when you hold the phone in one direction, but terrible in another. That is because your phone and the cell tower are communicating using a **very narrow beam of radio waves** — like a laser pointer instead of a light bulb.

This is called **mmWave (millimetre-wave) communication**, used in 5G networks. The beams are so narrow that if you walk even a few steps, you might lose the beam and your connection drops.

### The challenge

The base station (cell tower) has an array of antennas and can create many different beams pointing in different directions. It needs to constantly ask:

> _"Which beam should I use right now to best reach this user?"_

The naive answer is: **scan all beams every time** (called Exhaustive Beam Search, or EBS). This works but wastes a huge amount of time and energy — like checking every channel on a TV every second to find the one you want.

### Our solution

We train an AI agent to **predict** the right beam, or to decide **when** it is worth doing a full scan. The AI learns from experience, just like you learn which channel your favourite show is on and stop scanning all channels.

---

## 2. The Big Idea

We use a technique called **Deep Reinforcement Learning (DRL)**.

Think of it like training a dog:

| Dog training                            | Our AI                                              |
| --------------------------------------- | --------------------------------------------------- |
| Dog performs an action (sit, stay)      | Agent picks a beam action (Keep / Predict / Search) |
| You give the dog a treat or say "No!"   | The environment gives a reward or penalty           |
| Dog learns which actions earn treats    | Agent learns which actions earn high signal quality |
| Over many repetitions, the dog improves | Over many episodes, the agent improves              |

The AI we train is called a **DQN (Deep Q-Network)** — a neural network that learns how "valuable" each possible action is in any given situation.

### Three actions the AI can choose

| Action | Name    | What it does                                             | Cost       |
| ------ | ------- | -------------------------------------------------------- | ---------- |
| **0**  | Keep    | Stay on the current beam. Do nothing.                    | Free       |
| **1**  | Predict | Guess the best beam using the user's speed and direction | Small cost |
| **2**  | Search  | Scan ALL beams and pick the absolute best one            | Expensive  |

The AI learns to mostly use **Keep** and **Predict** (cheap), and only trigger a full **Search** when really needed — saving 80–90% of overhead compared to always searching.

---

## 3. Key Concepts Explained Simply

### 3.1 mmWave and 28 GHz

Radio waves come in many frequencies. The higher the frequency, the more data you can carry, but the shorter the range and the more sensitive to obstacles.

- **28 GHz** is a very high frequency used in 5G mmWave systems.
- Wavelength ≈ 10.7 mm (about the width of your fingernail) — hence "millimetre-wave".
- Signals at this frequency travel in very straight lines and are easily blocked by walls, rain, and even your own body.

### 3.2 Antenna Array and Beamforming

Instead of one antenna, the base station has **32 antennas in a row** (called a Uniform Linear Array, or ULA).

By sending signals from each antenna with a slightly different timing/phase, you can make the signals **add up** in one particular direction and cancel out in others. This creates a "beam".

```
Antennas:  [ ][ ][ ][ ][ ][ ][ ][ ]...  (32 total)
                         ↓
             Beam pointing in one direction  ──────→  User
```

**Beamforming** = the technique of controlling these phase shifts to steer the beam.

### 3.3 The Codebook

We cannot steer the beam to every possible angle — there are infinitely many. Instead, we pre-compute a set of **32 fixed beams** (called a codebook) that together cover all directions evenly.

Think of it like a clock face with 32 tick marks — we can only point to one of those 32 positions.

### 3.4 Channel and Path Loss

The **channel** describes how the radio signal travels from the base station to the user. In real life:

- The signal travels in multiple paths (bounces off buildings, cars, etc.).
- These multiple paths form **clusters** — groups of paths arriving from similar directions.
- The further away you are, the weaker the signal (**path loss**).
- There is random fading called **shadow fading** (like a cloud blocking the sun).

Our simulation models all of this mathematically.

### 3.5 SINR — the quality measure

**SINR** (Signal-to-Interference-plus-Noise Ratio) measures how good your signal is.

- High SINR → strong signal, clear connection, fast data.
- Low SINR → weak signal, poor connection, slow data.
- Measured in **dB** — every +3 dB roughly doubles the signal strength.

In our simulation, SINR ranges from about −10 dB (terrible) to +30 dB (excellent).

### 3.6 Spectral Efficiency

**Spectral Efficiency (SE)** tells you how many bits of data you can send per Hz of bandwidth.

Formula: `SE = log₂(1 + SINR)`

A higher SINR → higher SE → faster download speed.

### 3.7 Markov Decision Process (MDP)

This is the formal framework for teaching the AI. It has four parts:

| Part           | Symbol | In our project                         |
| -------------- | ------ | -------------------------------------- |
| **State**      | S      | What the AI currently observes         |
| **Action**     | A      | What the AI can do                     |
| **Reward**     | R      | How good was that action?              |
| **Transition** | T      | How the world changes after the action |

**Our state** (what the AI sees at each moment):

```
State = [ SINR_normalised,        ← How good is the current signal? (0 to 1)
          BeamIndex_normalised,    ← Which beam are we using?        (0 to 1)
          Velocity_normalised,     ← How fast is the user moving?    (0 to 1)
          SearchCounter_normalised ← How long since last full search? (0 to 1) ]
```

**Our reward** (score for the AI's decision):

```
Reward = α × SpectralEfficiency_normalised  −  β × SignallingOverhead

α = 0.7   (we care a lot about signal quality)
β = 0.2   (we also want to minimise wasted scans)
```

### 3.8 Neural Network (Q-Network)

The AI's "brain" is a simple neural network:

```
Input (4 numbers)
        ↓
  Dense layer (128 neurons) + ReLU activation
        ↓
  Dense layer (128 neurons) + ReLU activation
        ↓
Output (3 numbers) — one Q-value per action
```

**Q-value** = estimated long-term reward for taking that action in this state.
The AI always picks the action with the highest Q-value.

### 3.9 Double DQN

A known problem with basic DQN is that Q-values get too optimistic (over-estimated). **Double DQN** fixes this by using two networks:

- **Online network** — decides _which_ action is best.
- **Target network** — estimates _how good_ that action is.

Separating these two roles prevents the AI from fooling itself.

### 3.10 Experience Replay

Instead of learning from just the last moment, the AI stores thousands of past experiences in a **replay buffer** (like a memory bank). During training it randomly picks experiences from this bank.

Why random? Because consecutive moments are very similar — if you only learn from what just happened, you get stuck. Random sampling breaks this pattern.

### 3.11 ε-greedy Exploration

At the start of training, the AI knows nothing. If it always does what it thinks is best (exploiting), it will never discover better options.

**ε-greedy** strategy:

- With probability ε → pick a **random** action (explore)
- With probability 1−ε → pick the **best known** action (exploit)

ε starts at 1.0 (100% random) and slowly decays to 0.05 (5% random, 95% learned).

---

## 4. How the Project is Organised

```
DQnet BeamForming/
│
├── config.py              ← All settings in one place (change things here)
├── main.py                ← The script you run to train the AI
├── requirements.txt       ← List of Python packages needed
├── environment.yml        ← Conda environment definition
│
└── src/                   ← All the source code
    │
    ├── env/               ← The "world" the AI lives in
    │   ├── channel.py     ← Simulates the radio signal travelling through the air
    │   ├── mobility.py    ← Simulates the user walking around
    │   └── beam_env.py    ← Combines everything into one training environment
    │
    ├── agent/             ← The AI itself
    │   ├── networks.py    ← The neural network architecture
    │   ├── replay_buffer.py ← The memory bank of past experiences
    │   └── dqn_agent.py   ← The complete AI agent (decides, learns, saves)
    │
    └── utils/             ← Helper tools
        ├── codebook.py    ← Generates the 32 beams
        ├── metrics.py     ← Calculates SINR, reward, spectral efficiency
        └── visualization.py ← Creates plots and graphs
```

---

## 5. File-by-File Walkthrough

### `config.py` — The Control Panel

This is the most important file to understand. Every number that controls the simulation lives here. You should **never** scatter magic numbers through the code — change them here and everything updates automatically.

Key settings:

```python
CARRIER_FREQ_HZ = 28e9       # 28 GHz — the radio frequency
NUM_ANTENNAS    = 32         # Number of antennas at the base station
NUM_BEAMS       = 32         # Number of beams in the codebook
TX_POWER_DBM    = 30.0       # Transmit power = 1 Watt = 30 dBm

GM_ALPHA        = 0.85       # How smooth the user's movement is (0=chaotic, 1=straight line)
GM_MEAN_VELOCITY = 2.0       # Average walking speed in metres per second

REWARD_ALPHA    = 0.7        # How much we reward good signal quality
REWARD_BETA     = 0.2        # How much we penalise unnecessary beam searches

NUM_EPISODES    = 600        # How many training games to play
HIDDEN_SIZES    = [128, 128] # Neural network layer sizes
LEARNING_RATE   = 1e-3       # How fast the neural network learns (0.001)
```

---

### `src/utils/codebook.py` — The Beam Library

**What it does:** Creates the set of 32 beams that the base station can use.

Each beam is a mathematical vector that describes the phase shifts applied to each of the 32 antennas to point the signal in a particular direction.

**Key function:**

```python
codebook = generate_dft_codebook(n_antennas=32)
# Returns a 32×32 matrix of complex numbers.
# Column 0 = beam pointing hard left (-90°)
# Column 16 = beam pointing straight ahead (0°)
# Column 31 = beam pointing hard right (+90°)
```

**The steering vector formula** (what each beam looks like mathematically):

```
a(θ) = (1/√N) × [1,  e^{jπsin(θ)},  e^{j2πsin(θ)},  ...,  e^{j(N-1)πsin(θ)}]
```

In plain English: each antenna gets a phase shift that depends on the target angle θ. When you add all the antenna signals together, they reinforce in direction θ and cancel everywhere else.

---

### `src/utils/metrics.py` — The Scoreboard

**What it does:** Calculates all the important numbers — signal quality, data rate, and the reward the AI receives.

**Key functions:**

```python
# How strong is the received signal?
sinr_db = compute_sinr_db(rx_power_dbm, noise_power_dbm)

# How fast can we send data? (Shannon's formula)
spectral_efficiency = sinr_to_spectral_efficiency(sinr_db)
# Example: SINR = 10 dB → SE ≈ 3.46 bits/s/Hz

# What reward does the AI get for its action?
reward = compute_reward(sinr_db, action=0)  # action 0 = Keep
```

**The reward formula in detail:**

```
Reward = 0.7 × (how good is the signal, normalised to 0–1)
       − 0.2 × (cost of the action taken)

Action costs:
  Keep   = 0.00   (free)
  Predict = 0.05  (5% of a full search)
  Search  = 1.00  (full cost)
```

---

### `src/env/channel.py` — The Radio World Simulator

**What it does:** Simulates how the radio signal actually travels through the air from the base station to the user. This is the most mathematically complex file.

**The physics it models:**

1. **Path loss** — signal gets weaker with distance:

   ```
   Signal loss (dB) = 32.4 + 19.3 × log₁₀(distance_in_metres) + random_shadow_fading
   ```

   At 10 m away, the loss is about 51 dB. At 100 m, about 71 dB.

2. **Multipath clustering** — signal bounces off buildings and arrives in groups:
   - Randomly generates 3–5 clusters of signal paths
   - Each cluster has 20 individual rays arriving from slightly different angles
   - Rays within a cluster have similar directions (angular spread ≈ 33.6°)

3. **Random phases** — each ray has a random phase, causing the signals to add up or cancel in complex ways.

**Output:** A complex vector `h` of length 32 (one entry per antenna) that fully describes the channel at this moment.

```python
channel.update(ue_position=(50.0, 80.0))
# Returns h — a 32-element array of complex numbers
# The "dot product" of any beam vector with h tells you how strong the signal is
```

---

### `src/env/mobility.py` — The Walking User

**What it does:** Simulates a person walking around the simulation area using the Gauss-Markov mobility model.

**The Gauss-Markov model** produces realistic movement:

- Not completely random (a person walks in roughly the same direction for a while)
- Not perfectly straight (people turn, slow down, speed up)
- The `alpha` parameter controls this:
  - `alpha = 0` → completely random, changes direction every step
  - `alpha = 1` → perfectly straight line forever
  - `alpha = 0.85` → realistic pedestrian movement

**Update equations (one step at a time):**

```
new_speed     = 0.85 × old_speed     + 0.15 × 2.0 m/s  + random_noise
new_direction = 0.85 × old_direction + 0.15 × 0 radians + random_noise
new_position  = old_position + new_speed × 0.5 seconds × (cos(direction), sin(direction))
```

**Boundary reflection:** If the user walks to the edge of the 200×200 m area, they bounce back like a billiard ball.

---

### `src/env/beam_env.py` — The Training Arena

**What it does:** This is the central file that glues everything together. It is a **Gymnasium environment** — the same interface used by all modern RL research, so your code is compatible with thousands of existing tools.

**Every training "step" follows this sequence:**

```
1. User moves (mobility model)
         ↓
2. Channel updates (new multipath realisation for new position)
         ↓
3. Agent picks an action (Keep / Predict / Search)
         ↓
4. Environment applies the action:
     • Keep   → use the same beam as before
     • Predict → calculate where the user is heading, pick closest beam
     • Search  → scan all 32 beams, pick the best one
         ↓
5. Calculate SINR for the chosen beam
         ↓
6. Calculate reward
         ↓
7. Build the state vector and return it to the agent
```

**The Predict action** works like this:

- Look at the user's current speed and walking direction
- Estimate where they will be in 0.5 seconds
- Calculate what angle the base station will be from that predicted position
- Find the codebook beam that points most closely to that angle
- Switch to it

---

### `src/agent/networks.py` — The AI Brain

**What it does:** Defines the neural network architecture.

```
Input layer:  4 neurons  (SINR_norm, BeamIdx_norm, Velocity_norm, SearchCounter_norm)
                ↓
Hidden layer: 128 neurons  + ReLU activation
                ↓
Hidden layer: 128 neurons  + ReLU activation
                ↓
Output layer:  3 neurons  (Q-value for Keep, Q-value for Predict, Q-value for Search)
```

**ReLU activation** — a simple function: `output = max(0, input)`. It introduces non-linearity so the network can learn complex patterns, not just straight lines.

**Why linear output?** Q-values can be any real number (positive or negative), so we do not squash the output with sigmoid or softmax.

---

### `src/agent/replay_buffer.py` — The Memory Bank

**What it does:** Stores past experiences so the AI can learn from them later.

Think of it as a notebook. Every time something happens, we write it down:

```
Experience = (what I saw,  what I did,  what reward I got,  what happened next,  was it the end?)
           = (state,       action,       reward,              next_state,           done)
```

The notebook has 50,000 pages. When it is full, the oldest entries are erased (circular buffer).

During training, we pick 32 random entries and learn from those.

---

### `src/agent/dqn_agent.py` — The Complete AI Agent

**What it does:** The full Double DQN agent — it selects actions, stores experiences, and learns.

**Two neural networks:**

```
Online Q-network  → makes decisions, gets updated every training step
Target Q-network  → used to compute training targets, updated slowly via:
                     θ_target = 0.001 × θ_online + 0.999 × θ_target
```

This slow "Polyak averaging" update makes training stable. If we updated the target too fast, the training target would keep moving and the agent would chase its own tail.

**Learning (one gradient step):**

```python
# 1. Sample 32 random experiences from buffer
# 2. For each experience:
#    target = reward + 0.99 × Q_target(next_state, best_action_from_online_net)
#    prediction = Q_online(state, action_taken)
# 3. Loss = HuberLoss(prediction, target)
# 4. Update online network weights using Adam optimiser
# 5. Soft-update target network
```

**Huber loss** — similar to Mean Squared Error but less sensitive to large errors ("outliers"). More stable for RL training.

---

### `src/utils/visualization.py` — The Plotting Tools

**What it does:** Creates all the graphs after training.

| Function                   | What it plots                                                         |
| -------------------------- | --------------------------------------------------------------------- |
| `plot_training_curves`     | Reward vs. episode (shows the AI learning)                            |
| `plot_action_distribution` | Bar chart: how often did the AI use Keep / Predict / Search?          |
| `plot_beam_pattern`        | Array gain vs. angle for each beam (antenna radiation patterns)       |
| `plot_ue_trajectory`       | Bird's-eye view of the user's path, coloured by which beam was active |
| `plot_sinr_history`        | SINR over time during one episode                                     |

---

### `main.py` — The Entry Point

**What it does:** Runs everything. This is the only file you need to execute.

**What it does step by step:**

1. Prints a summary of your configuration.
2. Runs the **EBS baseline** — 10 episodes where the AI always does a full search. This is the "before AI" benchmark.
3. Creates the training environment and the Double DQN agent.
4. Runs `NUM_EPISODES = 600` training episodes.
5. Every 50 episodes, evaluates the current policy (no exploration, pure greedy).
6. Every 100 episodes, saves a checkpoint file.
7. At the end, prints the final results and creates all plots.

---

## 6. How to Set Up and Run the Project

### Step 1 — Create the conda environment

Open your Anaconda Prompt (search "Anaconda Prompt" in the Start menu) and run:

```bash
cd "c:/dev/projects/DQnet BeamForming"
conda env create -f environment.yml
```

This will download and install everything automatically. It may take 5–10 minutes.

### Step 2 — Activate the environment

```bash
conda activate beam_mgt_drl
```

You should see `(beam_mgt_drl)` appear at the start of your prompt. You must do this every time you open a new terminal.

### Step 3 — Run the training

```bash
python main.py
```

### Optional flags

```bash
# Train for 1000 episodes instead of 600
python main.py --episodes 1000

# Evaluate a saved model without retraining
python main.py --eval-only --ckpt checkpoints/ep0600.pt
```

---

## 7. What Happens When You Run It

Here is the full sequence of events when you run `python main.py`:

```
Startup
  └─ Prints config summary (frequency, antennas, episodes, etc.)

EBS Baseline Evaluation
  └─ Runs 10 episodes where the agent ALWAYS does a full beam search
  └─ Records the average reward — this is our target to beat

Training Loop (600 episodes)
  │
  ├─ Episode starts → user is placed at a random location
  │
  ├─ Each time step (up to 200 per episode):
  │   ├─ User moves (Gauss-Markov step)
  │   ├─ Channel updates (new random multipath)
  │   ├─ Agent picks action (ε-greedy)
  │   ├─ Environment applies action → computes SINR → computes reward
  │   ├─ Experience stored in replay buffer
  │   └─ If buffer has 1000+ entries: sample batch, do one gradient step
  │
  ├─ Every 10 episodes: print progress to console
  ├─ Every 50 episodes: evaluate greedy policy (pure exploitation)
  └─ Every 100 episodes: save checkpoint

Final Report
  └─ Prints final reward vs. EBS baseline
  └─ Prints overhead reduction percentage
  └─ Saves 4 plots to the runs/ folder
```

---

## 8. Understanding the Output

### Console output during training

```
  Ep    10/600 | Reward  -0.152 | Avg-20  -0.143 | ε 0.997
  Ep    20/600 | Reward  -0.089 | Avg-20  -0.121 | ε 0.993
  ...
  Ep   600/600 | Reward   0.412 | Avg-20   0.398 | ε 0.050
```

- **Reward** — the AI's score this episode. Should increase over time.
- **Avg-20** — average over the last 20 episodes. Smoother than single-episode reward.
- **ε** — current exploration rate. Starts at 1.0, decays to 0.05.

### Evaluation output every 50 episodes

```
  ── Eval ep 50 ──  mean=0.213  EBS-baseline=0.141  improvement=51.1%
```

- **mean** — average greedy (no exploration) reward.
- **EBS-baseline** — the always-search benchmark.
- **improvement** — how much better the AI is vs. always searching.

### Final report

```
  Final eval reward : 0.421
  EBS baseline      : 0.141
  Overhead reduction: 83.4%
```

`Overhead reduction = 100% × (1 − fraction of Search actions used)`

If this is ≥ 80%, your DRL agent is significantly outperforming the naive baseline.

### Saved plots (in the `runs/` folder)

| File                      | What it shows                                      |
| ------------------------- | -------------------------------------------------- |
| `training_curves.png`     | Learning curve — reward should trend upward        |
| `action_distribution.png` | How often the AI chose Keep / Predict / Search     |
| `ue_trajectory.png`       | The user's path, coloured by which beam was active |
| `sinr_history.png`        | Signal quality over one episode                    |

---

## 9. How to Tweak Things

All tweaks are made in [config.py](config.py). You never need to edit any other file just to experiment.

### Make the user move faster

```python
GM_MEAN_VELOCITY = 5.0   # Was 2.0 m/s (pedestrian), now 5.0 m/s (cyclist)
```

### Use a larger antenna array (more beams, narrower beams)

```python
NUM_ANTENNAS = 64
NUM_BEAMS    = 64
```

### Prioritise overhead reduction over signal quality

```python
REWARD_ALPHA = 0.4   # Less emphasis on signal quality
REWARD_BETA  = 0.5   # More penalty for doing a full search
```

### Train for longer

```python
NUM_EPISODES    = 1200
EPS_DECAY_STEPS = 600_000   # Also extend the exploration phase
```

### Change the network size

```python
HIDDEN_SIZES = [256, 256, 256]   # Deeper / wider network
```

---

## 10. Glossary

| Term                    | Plain English meaning                                                          |
| ----------------------- | ------------------------------------------------------------------------------ |
| **5G NR mmWave**        | Fifth-generation mobile network using millimetre-wave frequencies (24–100 GHz) |
| **Antenna array**       | Multiple antennas working together to steer a radio beam                       |
| **Beamforming**         | Steering a radio signal like a spotlight by adjusting antenna phase shifts     |
| **Codebook**            | A pre-computed library of beam directions                                      |
| **DFT**                 | Discrete Fourier Transform — a mathematical tool used to design the codebook   |
| **DQN**                 | Deep Q-Network — a neural network that estimates action values                 |
| **Double DQN**          | Improved DQN that uses two networks to avoid over-optimistic estimates         |
| **EBS**                 | Exhaustive Beam Search — scanning all beams to find the best one               |
| **Episode**             | One complete training run from UE placement until max steps reached            |
| **ε-greedy**            | Exploration strategy: explore randomly with probability ε, exploit otherwise   |
| **Gauss-Markov**        | A mobility model with smooth, correlated random movement                       |
| **Gymnasium**           | A Python library providing a standard interface for RL environments            |
| **Huber loss**          | A loss function robust to outliers, combining L1 and L2 properties             |
| **MDP**                 | Markov Decision Process — the formal framework for sequential decision-making  |
| **mmWave**              | Millimetre-wave radio frequencies (24–100 GHz) used in 5G                      |
| **MLP**                 | Multi-Layer Perceptron — a basic fully-connected neural network                |
| **Path loss**           | The weakening of a signal as it travels through space                          |
| **Polyak averaging**    | Slowly blending two sets of neural network weights for stability               |
| **Q-value**             | The estimated long-term reward for taking an action in a given state           |
| **ReLU**                | Rectified Linear Unit: `max(0, x)` — a simple non-linear activation function   |
| **Replay buffer**       | A memory bank storing past experiences for random sampling during training     |
| **SINR**                | Signal-to-Interference-plus-Noise Ratio — a measure of signal quality          |
| **Soft update**         | Gradually updating the target network weights (Polyak averaging)               |
| **Spectral efficiency** | Data rate per Hz of bandwidth: `log₂(1 + SINR)` bits/s/Hz                      |
| **Steering vector**     | A mathematical vector describing the phase shifts for one beam direction       |
| **ULA**                 | Uniform Linear Array — antennas equally spaced in a straight line              |
| **UE**                  | User Equipment — the mobile device (your phone)                                |

---

_Generated as part of the DQnet BeamForming M-Tech research project._
