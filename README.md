# DQnet BeamForming

Deep reinforcement learning for beam management in mmWave 5G networks. A Double
DQN agent learns when to keep the current beam, predict a new one, or trigger a
full exhaustive beam search (EBS) — reducing signaling overhead while
maintaining link quality (SINR) as the user equipment moves.

## Problem

mmWave beams are narrow, so a base station must constantly re-select the best
beam to track a moving user. Always scanning every beam (EBS) is accurate but
wastes time/energy. This project trains an agent to pick cheaper actions
(`Keep` / `Predict`) most of the time and fall back to `Search` only when
needed.

| Action | Name    | Description                                                   | Overhead |
| ------ | ------- | ------------------------------------------------------------- | -------- |
| 0      | Keep    | Stay on the current beam                                       | 0        |
| 1      | Predict | Point the beam at a noisy, one-slot-old GNSS position report   | 0.05     |
| 2      | Search  | Exhaustive beam search over the 32-beam DFT codebook           | 1        |

## Simulator (v2)

* 28 GHz, 32-element ULA at the BS, 400 MHz bandwidth, 20 ms decision slot
* 3GPP TR 38.901 UMi Street Canyon path loss, LOS probability and shadowing
* Spatially consistent channel: direct path + 4 fixed single-bounce scatterer
  clusters, Doppler-consistent phases
* Markov LOS blockage whose rate grows with UE speed
* Gauss-Markov mobility: quasi-static, pedestrian, cyclist and vehicular users
* Reward `r = 0.7 * SE_norm - beta * overhead`; 6-feature state

Version 1 of the simulator (used in early drafts) had path-loss, reward,
channel-memory and exploration bugs; v2 replaces it.

## Project structure

```
config.py            # all constants (channel, mobility, MDP, agent, energy model)
src/
  env/               # MmWaveChannel, GaussMarkovMobility, BeamManagementEnv (Gymnasium)
  agent/             # Double DQN agent, MLP and GRU Q-networks, replay buffer
  utils/             # DFT codebook, SNR/SE metrics, reward, plotting
  baselines.py       # rule-based policies + run_policy() evaluator
experiments/
  run_paper.py       # train DDQN agents (MLP / GRU, 10 seeds x 4 scenarios)
  select_agents.py   # validation-based agent selection
  make_figures.py    # development figures
  final_eval.py      # final evaluation: tune on validation, test once
  final_analysis.py  # paired t-tests with Holm-Bonferroni correction
  final_tables.py    # LaTeX table formatting
```

## Setup

```bash
conda env create -f environment.yml
conda activate beam_mgt_drl
```

or with pip:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python -m experiments.run_paper train      # MLP agents (+ reward-weight sweep)
python -m experiments.run_paper gru        # GRU agents
python -m experiments.final_eval           # tune baselines, evaluate everything once
python -m experiments.final_analysis       # statistics and summary
```

Set `NPROC` to control the number of parallel processes. Results are written
to `results/` (not tracked). `main.py` and `GUIDE.md` describe the original
v1 pipeline and are kept for reference.
