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

| Action | Name    | Description                                  | Cost       |
| ------ | ------- | --------------------------------------------- | ---------- |
| 0      | Keep    | Stay on current beam                           | Free       |
| 1      | Predict | Predict best beam from UE velocity/direction    | Low        |
| 2      | Search  | Exhaustive beam search over the full codebook   | High       |

## Project structure

```
config.py           # Centralized hyperparameters (channel, mobility, DQN, MDP)
main.py              # Training / evaluation entry point
src/
  env/               # mmWave channel model, Gauss-Markov mobility, BeamManagementEnv
  agent/             # Double DQN agent, Q-network, replay buffer
  utils/             # DFT codebook, SINR/metrics, plotting
GUIDE.md             # Beginner-friendly walkthrough of the concepts and code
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
python main.py                          # train with default config
python main.py --episodes 1000          # override episode count
python main.py --eval-only --ckpt checkpoints/ep0600.pt   # evaluate a checkpoint
```

Training logs to `runs/` (TensorBoard + plots) and saves checkpoints to
`checkpoints/`. An EBS-only baseline is evaluated first to establish the
upper-bound SINR / lower-bound efficiency reference.

See [GUIDE.md](GUIDE.md) for a from-scratch explanation of the channel model,
DRL formulation, and reward function.
