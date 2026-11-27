"""
Paper experiment pipeline (v2 simulator).

  python -m experiments.run_paper train      # DDQN: scenarios × seeds (+ β sweep)
  python -m experiments.run_paper baselines  # rule-based baselines + oracle
  python -m experiments.run_paper all

Protocol
────────
* Training episodes use seeds  10_000·k + ep  (k = agent seed) — a fresh
  geometry, scatterer set, LOS state and trajectory every episode.
* Validation (hyper-parameter selection for baselines, learning curves) uses
  VAL_SEEDS; the reported numbers use the disjoint TEST_SEEDS.
* All policies are evaluated on the same TEST_SEEDS (common random numbers).
Results are written as JSON to results/.
"""

import os, sys, json, time
from pathlib import Path
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg

OUT = ROOT / os.environ.get("RESULTS_DIR", "results")
N_AGENT_SEEDS = 10
VAL_SEEDS = list(range(900_000, 900_050))       # 50 episodes
TEST_SEEDS = list(range(500_000, 500_200))      # 200 episodes = 50 000 slots
BETA_SWEEP = [0.05, 0.1, 0.4, 0.8]              # pedestrian scenario, 5 seeds each
N_SWEEP_SEEDS = 5

SCENARIOS = {
    "quasi_static": dict(label="Quasi-static (0.5 m/s)",
                         override={"GM_MEAN_VELOCITY": 0.5, "GM_ALPHA": 0.98,
                                   "GM_SIGMA_VELOCITY": 0.1, "GM_SIGMA_DIRECTION": 0.05}),
    "pedestrian":   dict(label="Pedestrian (2 m/s)",
                         override={"GM_MEAN_VELOCITY": 2.0, "GM_ALPHA": 0.85,
                                   "GM_SIGMA_VELOCITY": 0.5, "GM_SIGMA_DIRECTION": 0.3}),
    "cyclist":      dict(label="Cyclist (5 m/s)",
                         override={"GM_MEAN_VELOCITY": 5.0, "GM_ALPHA": 0.85,
                                   "GM_SIGMA_VELOCITY": 1.0, "GM_SIGMA_DIRECTION": 0.4}),
    "vehicular":    dict(label="Vehicular (15 m/s)",
                         override={"GM_MEAN_VELOCITY": 15.0, "GM_ALPHA": 0.75,
                                   "GM_SIGMA_VELOCITY": 2.5, "GM_SIGMA_DIRECTION": 0.6}),
}


def _summ(r: dict) -> dict:
    """Per-episode arrays -> JSON-serialisable lists."""
    return {k: [float(x) for x in v] for k, v in r.items()}


# ─── DDQN training job ────────────────────────────────────────────────────────

HISTORY = 8                                   # GRU window (slots) = 160 ms
FEAT = cfg.STATE_SIZE + cfg.ACTION_SIZE       # obs + one-hot previous action


class HistoryWindow:
    """Rolling window of [obs, one-hot(previous action)] for the recurrent agent."""

    def __init__(self, H=HISTORY):
        self.H = H
        self.buf = None

    def reset(self, obs):
        x = np.concatenate([obs, np.zeros(cfg.ACTION_SIZE, np.float32)])
        self.buf = np.tile(x, (self.H, 1)).astype(np.float32)
        return self.buf.ravel().copy()

    def push(self, obs, prev_action):
        oh = np.zeros(cfg.ACTION_SIZE, np.float32); oh[prev_action] = 1.0
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1] = np.concatenate([obs, oh])
        return self.buf.ravel().copy()


def make_agent(arch: str, seed: int):
    from src.agent.dqn_agent import DoubleDQNAgent
    from src.agent.networks import RecurrentQNetwork
    fac, ssize = None, cfg.STATE_SIZE
    if arch == "gru":
        ssize = HISTORY * FEAT
        fac = lambda: RecurrentQNetwork(FEAT, HISTORY, cfg.ACTION_SIZE, 64, [128])
    return DoubleDQNAgent(
        state_size=ssize, action_size=cfg.ACTION_SIZE,
        hidden_sizes=cfg.HIDDEN_SIZES, learning_rate=cfg.LEARNING_RATE,
        gamma=cfg.GAMMA, tau=cfg.SOFT_UPDATE_TAU, grad_clip_norm=cfg.GRAD_CLIP_NORM,
        buffer_capacity=cfg.REPLAY_BUFFER_SIZE, batch_size=cfg.BATCH_SIZE,
        warmup_steps=cfg.WARMUP_STEPS, eps_start=cfg.EPS_START, eps_end=cfg.EPS_END,
        eps_decay_steps=cfg.EPS_DECAY_STEPS, seed=seed, device="cpu",
        network_factory=fac,
    )


class GreedyHistory:
    """Greedy policy for the recurrent agent (maintains its own history window)."""
    name = "DDQN-GRU"

    def __init__(self, agent):
        import torch
        self.agent, self.torch, self.win, self.prev = agent, torch, HistoryWindow(), None

    def reset(self):
        self.prev = None

    def __call__(self, obs, t):
        x = self.win.reset(obs) if self.prev is None else self.win.push(obs, self.prev)
        with self.torch.no_grad():
            a = int(self.agent.q_net(self.torch.as_tensor(x).unsqueeze(0)).argmax(1))
        self.prev = a
        return a


def make_policy(result: dict, ckpt_path):
    """Rebuild the greedy policy of a trained agent from its result JSON + checkpoint."""
    from src.baselines import Greedy
    arch = result.get("arch", "mlp")
    ag = make_agent(arch, 0)
    ag.load(str(result.get("ckpt", ckpt_path)))
    return GreedyHistory(ag) if arch == "gru" else Greedy(ag)


def train_job(job):
    import torch
    torch.set_num_threads(1)
    from src.env.beam_env import BeamManagementEnv
    from src.baselines import Greedy, run_policy

    scen, seed, beta = job[:3]
    arch = job[3] if len(job) > 3 else "mlp"
    tag = f"{scen}_b{beta:g}_s{seed}"
    sub = "ddqn" if arch == "mlp" else f"ddqn_{arch}"
    path = OUT / sub / f"{tag}.json"
    if path.exists():
        return f"{arch}:{tag}", "cached"
    ov = dict(SCENARIOS[scen]["override"], REWARD_BETA=beta)

    np.random.seed(seed); torch.manual_seed(seed)
    agent = make_agent(arch, seed)
    greedy = GreedyHistory(agent) if arch == "gru" else Greedy(agent)
    t0 = time.time()
    ep_rewards, curve = [], []
    for ep in range(cfg.NUM_EPISODES):
        env = BeamManagementEnv(ov, seed=10_000 * (seed + 1) + ep)
        obs, _ = env.reset()
        win = HistoryWindow()
        x = win.reset(obs) if arch == "gru" else obs
        R, done = 0.0, False
        while not done:
            a = agent.select_action(x)
            nobs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            nx = win.push(nobs, a) if arch == "gru" else nobs
            agent.store(x, a, r, nx, False)   # time-limit truncation is not terminal
            agent.learn()
            x, R = nx, R + r
        ep_rewards.append(R)
        if (ep + 1) % cfg.EVAL_EVERY_EPISODES == 0:
            v = run_policy(greedy, ov, VAL_SEEDS[:20])
            curve.append([ep + 1, float(v["reward"].mean())])

    test = run_policy(greedy, ov, TEST_SEEDS)
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    ckpt = OUT / "ckpt" / (f"{tag}.pt" if arch == "mlp" else f"{arch}_{tag}.pt")
    agent.save(str(ckpt))
    res = dict(scenario=scen, seed=seed, beta=beta, arch=arch, ckpt=str(ckpt),
               train_time_s=time.time() - t0,
               episode_rewards=ep_rewards, val_curve=curve, test=_summ(test))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return f"{arch}:{tag}", f"{time.time() - t0:.0f}s  test R={test['reward'].mean():.1f}"


# ─── Baselines job ────────────────────────────────────────────────────────────

def baseline_job(job):
    from src.baselines import Fixed, Periodic, Threshold, run_policy
    from src.env.beam_env import KEEP, PREDICT, SEARCH, HIER
    scen, beta = job
    path = OUT / "baselines" / f"{scen}_b{beta:g}.json"
    if path.exists():
        return scen, "cached"
    ov = dict(SCENARIOS[scen]["override"], REWARD_BETA=beta)
    fams = {
        "EBS":       [Fixed(SEARCH, "EBS")],
        "HBS":       [Fixed(HIER, "HBS")],
        "Predict":   [Fixed(PREDICT, "Predict-only")],
        "Periodic":  [Periodic(p) for p in (2, 5, 10, 25, 50, 100, 250)],
        "Threshold": [Threshold(d, KEEP) for d in (1, 2, 3, 6, 10, 15)],
        "Thr-Pred":  [Threshold(d, PREDICT) for d in (3, 6, 10, 15, 20)],
    }
    res = {"scenario": scen, "beta": beta, "families": {}}
    for fam, pols in fams.items():
        grid = []
        for p in pols:
            val = run_policy(p, ov, VAL_SEEDS)
            test = run_policy(p, ov, TEST_SEEDS)
            grid.append(dict(name=p.name, val_reward=float(val["reward"].mean()), test=_summ(test)))
        best = int(np.argmax([g["val_reward"] for g in grid]))   # tuned on validation only
        res["families"][fam] = dict(grid=grid, best=best)
    res["oracle"] = _summ(run_policy(None, ov, TEST_SEEDS, oracle=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return scen, "done"


def main(what: str):
    OUT.mkdir(exist_ok=True)
    jobs_b = [(s, cfg.REWARD_BETA) for s in SCENARIOS] + [("pedestrian", b) for b in BETA_SWEEP]
    jobs_t = [(s, k, cfg.REWARD_BETA) for k in range(N_AGENT_SEEDS) for s in SCENARIOS]
    jobs_t += [("pedestrian", k, b) for b in BETA_SWEEP for k in range(N_SWEEP_SEEDS)]
    n = int(os.environ.get("NPROC", os.cpu_count() or 4))
    with Pool(n) as pool:
        if what in ("baselines", "all"):
            for tag, msg in pool.imap_unordered(baseline_job, jobs_b):
                print(f"[baseline] {tag}: {msg}", flush=True)
        if what == "gru":
            jobs_g = [(s, k, cfg.REWARD_BETA, "gru") for k in range(N_AGENT_SEEDS) for s in SCENARIOS]
            for i, (tag, msg) in enumerate(pool.imap_unordered(train_job, jobs_g), 1):
                print(f"[gru {i}/{len(jobs_g)}] {tag}: {msg}", flush=True)
        if what in ("train", "all"):
            for i, (tag, msg) in enumerate(pool.imap_unordered(train_job, jobs_t), 1):
                print(f"[train {i}/{len(jobs_t)}] {tag}: {msg}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
