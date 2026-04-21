"""
DQnet BeamForming — training and evaluation entry point.

Usage
─────
    python main.py                         # train with default config
    python main.py --episodes 1000         # override number of episodes
    python main.py --eval-only --ckpt checkpoints/ep600.pt  # evaluation run

What this script does
─────────────────────
1.  Instantiates the BeamManagementEnv (mmWave channel + Gauss-Markov UE).
2.  Trains a Double DQN agent with ε-greedy exploration.
3.  Logs per-episode reward, SINR, and action distribution.
4.  Evaluates the greedy policy every EVAL_EVERY_EPISODES episodes.
5.  Saves checkpoints and training curves.

Baseline comparison
────────────────────
A greedy EBS-only policy is evaluated at the start to establish the
"always search" baseline (100 % overhead but always optimal beam).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Make sure the project root is on the Python path
sys.path.insert(0, str(Path(__file__).parent))

import config as cfg
from src.env.beam_env import BeamManagementEnv
from src.agent.dqn_agent import DoubleDQNAgent
from src.utils.visualization import (
    plot_training_curves,
    plot_action_distribution,
    plot_ue_trajectory,
    plot_sinr_history,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def run_episode(
    env: BeamManagementEnv,
    agent: DoubleDQNAgent,
    train: bool = True,
) -> tuple[float, list[int]]:
    """
    Run one episode.

    Args:
        env:   The beam management environment.
        agent: The Double DQN agent.
        train: If True, store transitions and call learn().
               If False, act greedily (ε = 0) for evaluation.

    Returns:
        (total_reward, action_log)
    """
    obs, _ = env.reset()
    total_reward = 0.0
    actions: list[int] = []
    done = False

    while not done:
        if train:
            action = agent.select_action(obs)
        else:
            # Greedy policy (no exploration)
            with torch.no_grad():
                s = torch.tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
                action = int(agent.q_net(s).argmax(dim=1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        if train:
            agent.store(obs, action, reward, next_obs, done)
            agent.learn()

        obs = next_obs
        total_reward += reward
        actions.append(action)

    return total_reward, actions


def evaluate_agent(
    agent: DoubleDQNAgent,
    n_episodes: int = 10,
    seed_offset: int = 1000,
) -> float:
    """Return mean cumulative reward over n_episodes greedy rollouts."""
    rewards = []
    for i in range(n_episodes):
        eval_env = BeamManagementEnv(seed=cfg.SEED + seed_offset + i)
        ep_reward, _ = run_episode(eval_env, agent, train=False)
        rewards.append(ep_reward)
    return float(np.mean(rewards))


def evaluate_ebs_baseline(n_episodes: int = 10) -> float:
    """
    Exhaustive Beam Search (EBS) baseline: always action=2 (Search).
    Optimal beam, maximum overhead — establishes the upper bound on SINR
    and lower bound on efficiency.
    """
    rewards = []
    for i in range(n_episodes):
        env = BeamManagementEnv(seed=cfg.SEED + 2000 + i)
        obs, _ = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            _, reward, terminated, truncated, _ = env.step(2)   # always Search
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)
    return float(np.mean(rewards))


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)

    Path(cfg.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.LOG_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  DQnet BeamForming — Double DQN Beam Management")
    print("=" * 60)
    print(f"  Device       : {('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"  Antennas     : {cfg.NUM_ANTENNAS}   Beams : {cfg.NUM_BEAMS}")
    print(f"  Carrier      : {cfg.CARRIER_FREQ_HZ / 1e9:.0f} GHz")
    print(f"  Bandwidth    : {cfg.BANDWIDTH_HZ / 1e6:.0f} MHz")
    print(f"  Episodes     : {args.episodes}")
    print(f"  Reward α/β   : {cfg.REWARD_ALPHA} / {cfg.REWARD_BETA}")
    print("=" * 60)

    # ── EBS baseline ──────────────────────────────────────────────────────────
    print("\n[Baseline] Evaluating EBS-only policy …")
    ebs_reward = evaluate_ebs_baseline(n_episodes=10)
    print(f"  EBS baseline mean reward : {ebs_reward:.3f}")

    # ── Environment & agent ───────────────────────────────────────────────────
    train_env = BeamManagementEnv(seed=cfg.SEED)

    if args.eval_only and args.ckpt:
        agent = DoubleDQNAgent(
            state_size      = cfg.STATE_SIZE,
            action_size     = cfg.ACTION_SIZE,
            hidden_sizes    = cfg.HIDDEN_SIZES,
            learning_rate   = cfg.LEARNING_RATE,
            gamma           = cfg.GAMMA,
            tau             = cfg.SOFT_UPDATE_TAU,
            grad_clip_norm  = cfg.GRAD_CLIP_NORM,
            buffer_capacity = cfg.REPLAY_BUFFER_SIZE,
            batch_size      = cfg.BATCH_SIZE,
            warmup_steps    = cfg.WARMUP_STEPS,
            eps_start       = 0.0,  # greedy
            eps_end         = 0.0,
            eps_decay_steps = 1,
            seed            = cfg.SEED,
        )
        agent.load(args.ckpt)
        print(f"\n[Eval] Loaded checkpoint: {args.ckpt}")
        mean_r = evaluate_agent(agent, n_episodes=cfg.EVAL_EPISODES)
        print(f"  Mean eval reward : {mean_r:.3f}  (EBS baseline: {ebs_reward:.3f})")
        return

    agent = DoubleDQNAgent(
        state_size      = cfg.STATE_SIZE,
        action_size     = cfg.ACTION_SIZE,
        hidden_sizes    = cfg.HIDDEN_SIZES,
        learning_rate   = cfg.LEARNING_RATE,
        gamma           = cfg.GAMMA,
        tau             = cfg.SOFT_UPDATE_TAU,
        grad_clip_norm  = cfg.GRAD_CLIP_NORM,
        buffer_capacity = cfg.REPLAY_BUFFER_SIZE,
        batch_size      = cfg.BATCH_SIZE,
        warmup_steps    = cfg.WARMUP_STEPS,
        eps_start       = cfg.EPS_START,
        eps_end         = cfg.EPS_END,
        eps_decay_steps = cfg.EPS_DECAY_STEPS,
        seed            = cfg.SEED,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    episode_rewards : list[float] = []
    eval_rewards    : list[float] = []
    all_actions     : list[int]   = []

    print("\n[Training] Starting …\n")
    for ep in range(1, args.episodes + 1):
        ep_reward, ep_actions = run_episode(train_env, agent, train=True)
        episode_rewards.append(ep_reward)
        all_actions.extend(ep_actions)

        # Console logging
        if ep % 10 == 0:
            recent = np.mean(episode_rewards[-20:])
            print(
                f"  Ep {ep:5d}/{args.episodes} | "
                f"Reward {ep_reward:7.3f} | "
                f"Avg-20 {recent:7.3f} | "
                f"ε {agent.epsilon:.3f}"
            )

        # Periodic evaluation
        if ep % cfg.EVAL_EVERY_EPISODES == 0:
            mean_eval = evaluate_agent(agent, n_episodes=cfg.EVAL_EPISODES)
            eval_rewards.append(mean_eval)
            print(
                f"\n  ── Eval ep {ep} ──  mean={mean_eval:.3f}  "
                f"EBS-baseline={ebs_reward:.3f}  "
                f"improvement={100*(mean_eval-ebs_reward)/abs(ebs_reward+1e-8):.1f}%\n"
            )

        # Checkpoint
        if ep % cfg.SAVE_EVERY_EPISODES == 0:
            ckpt_path = f"{cfg.CHECKPOINT_DIR}/ep{ep:04d}.pt"
            agent.save(ckpt_path)
            print(f"  Checkpoint saved → {ckpt_path}")

    # ── Final evaluation ──────────────────────────────────────────────────────
    final_reward = evaluate_agent(agent, n_episodes=cfg.EVAL_EPISODES)
    print("\n" + "=" * 60)
    print(f"  Training complete.")
    print(f"  Final eval reward : {final_reward:.3f}")
    print(f"  EBS baseline      : {ebs_reward:.3f}")
    print(f"  Overhead reduction: {100*(1.0 - np.mean([a==2 for a in all_actions])):.1f}%")
    print("=" * 60)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        episode_rewards,
        eval_rewards,
        eval_interval = cfg.EVAL_EVERY_EPISODES,
        save_path     = f"{cfg.LOG_DIR}/training_curves.png",
    )
    plot_action_distribution(
        all_actions,
        save_path = f"{cfg.LOG_DIR}/action_distribution.png",
    )

    # Plot one greedy evaluation episode in detail
    demo_env = BeamManagementEnv(seed=cfg.SEED + 9999)
    run_episode(demo_env, agent, train=False)
    plot_ue_trajectory(
        demo_env.position_log,
        beam_log  = demo_env.beam_log,
        save_path = f"{cfg.LOG_DIR}/ue_trajectory.png",
    )
    plot_sinr_history(
        demo_env.sinr_log,
        save_path = f"{cfg.LOG_DIR}/sinr_history.png",
    )


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQnet BeamForming — DRL beam management")
    parser.add_argument("--episodes",  type=int,  default=cfg.NUM_EPISODES,
                        help="Number of training episodes")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training; evaluate a checkpoint")
    parser.add_argument("--ckpt",      type=str,  default=None,
                        help="Path to checkpoint file (used with --eval-only)")
    main(parser.parse_args())
