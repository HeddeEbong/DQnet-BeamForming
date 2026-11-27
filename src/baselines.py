"""
Rule-based beam-management baselines.

Every policy is a callable  policy(obs, t, info) -> action  that is reset per
episode via ``policy.reset()``.  Observations follow BeamManagementEnv.
"""

import numpy as np

import config as cfg
from src.env.beam_env import KEEP, PREDICT, SEARCH, HIER


class _Policy:
    name = "policy"
    drop_db = None      # true (unclipped) SNR drop since last sweep, set by run_policy

    def _drop(self, obs):
        return self.drop_db if self.drop_db is not None else obs[4] * cfg.DROP_NORM_DB

    def reset(self):
        pass


class Fixed(_Policy):
    """Always take the same action (EBS, HBS, Predict-only, Keep-only)."""

    def __init__(self, action: int, name: str):
        self.action, self.name = action, name

    def __call__(self, obs, t):
        return self.action


class Periodic(_Policy):
    """Full sweep every P slots, keep otherwise (NR-style periodic beam sweep)."""

    def __init__(self, period: int, between: int = KEEP):
        self.period, self.between = period, between
        self.name = f"Periodic-EBS (P={period})"

    def __call__(self, obs, t):
        return SEARCH if (t + 1) % self.period == 0 else self.between


class Threshold(_Policy):
    """
    Reactive trigger: take ``base`` each slot, run a full sweep when the serving
    SNR has dropped by at least ``delta_db`` relative to the last sweep.
    base = KEEP  -> classical beam-failure-style trigger.
    base = PREDICT -> position-aided tracking with sweep fallback.
    """

    def __init__(self, delta_db: float, base: int = KEEP):
        self.delta, self.base = delta_db, base
        tag = "Keep" if base == KEEP else "Predict"
        self.name = f"Threshold-{tag} (δ={delta_db:g} dB)"

    def __call__(self, obs, t):
        return SEARCH if self._drop(obs) >= self.delta else self.base


class Escalation(_Policy):
    """
    Hand-designed escalation rule (mirrors the behaviour the DDQN learned):
    Keep while the SNR drop since the last sweep is < δ1; Predict when it is
    ≥ δ1; full sweep when it is ≥ δ2 (δ2 > δ1; δ2 = inf disables sweeping).
    """

    def __init__(self, d1: float, d2: float):
        self.d1, self.d2 = d1, d2
        self.name = f"Escalation (δ1={d1:g}, δ2={'∞' if np.isinf(d2) else f'{d2:g}'} dB)"

    def __call__(self, obs, t):
        drop_db = self._drop(obs)
        if drop_db >= self.d2:
            return SEARCH
        if drop_db >= self.d1:
            return PREDICT
        return KEEP


class PeriodicPredict(_Policy):
    """Predict every K slots, full sweep when the drop since the last sweep is ≥ δ."""

    def __init__(self, K: int, delta_db: float):
        self.K, self.delta = K, delta_db
        self.name = f"Periodic-Predict + threshold (K={K}, δ={delta_db:g} dB)"

    def __call__(self, obs, t):
        if self._drop(obs) >= self.delta:
            return SEARCH
        return PREDICT if (t + 1) % self.K == 0 else KEEP


class Greedy(_Policy):
    """Wraps a trained DQN agent as a greedy policy."""

    def __init__(self, agent, name="DDQN (proposed)"):
        import torch
        self.agent, self.name, self._torch = agent, name, torch

    def __call__(self, obs, t):
        with self._torch.no_grad():
            s = self._torch.as_tensor(obs, dtype=self._torch.float32).unsqueeze(0)
            return int(self.agent.q_net(s).argmax(dim=1).item())


def run_policy(policy, override: dict, seeds, oracle: bool = False) -> dict:
    """
    Evaluate a policy on a fixed list of episode seeds (common random numbers:
    the channel and mobility realisations do not depend on the actions).

    Returns per-episode arrays of reward, SNR, SE, overhead, outage, alignment
    and action fractions.  ``oracle=True`` evaluates the genie upper bound
    (best beam every slot at zero overhead).
    """
    from src.env.beam_env import BeamManagementEnv
    c = override or {}
    alpha = c.get("REWARD_ALPHA", cfg.REWARD_ALPHA)
    out = {k: [] for k in ("reward", "snr", "se", "overhead", "outage",
                           "aligned", "keep", "predict", "search", "hier",
                           "tput_eff", "ee", "ue_train_mw")}
    rho = cfg.TRAIN_TIME_FRAC
    p_bs = 10 ** ((cfg.TX_POWER_DBM - 30) / 10) / cfg.PA_EFFICIENCY + cfg.BS_CIRCUIT_POWER_W
    from src.utils.metrics import compute_reward
    for sd in seeds:
        env = BeamManagementEnv(override, seed=int(sd))
        obs, _ = env.reset()
        if policy is not None:
            policy.reset()
        R, snr, se, oh, acts, al = 0.0, [], [], [], [], []
        for t in range(env._cfg.MAX_EPISODE_STEPS):
            if not oracle:
                policy.drop_db = float(env._ref_snr - env._snr)
            a = SEARCH if oracle else policy(obs, t)
            obs, r, _, _, info = env.step(a)
            if oracle:
                r = compute_reward(info["best_sinr_db"], 0, alpha=alpha, beta=0.0,
                                   sinr_min_db=env._cfg.SINR_MIN_DB,
                                   sinr_max_db=env._cfg.SINR_MAX_DB)
                info = dict(info, overhead=0.0, sinr_db=info["best_sinr_db"], se=info["best_se"])
            R += r
            snr.append(info["sinr_db"]); se.append(info["se"]); oh.append(info["overhead"])
            al.append(info["best_sinr_db"] - info["sinr_db"] <= 3.0)
            acts.append(a)
        acts = np.array(acts)
        out["reward"].append(R)
        out["snr"].append(float(np.mean(snr)))
        out["se"].append(float(np.mean(se)))
        out["overhead"].append(float(np.mean(oh)))
        out["outage"].append(float(np.mean(np.array(snr) < env._cfg.OUTAGE_SNR_DB)))
        out["aligned"].append(float(np.mean(al)))
        # Energy metrics: data is sent only in the (1 - rho*o) part of each slot.
        tput = float(np.mean((1.0 - rho * np.array(oh)) * np.array(se)))      # bit/s/Hz
        out["tput_eff"].append(tput)
        out["ee"].append(tput * cfg.BANDWIDTH_HZ / p_bs / 1e6)                 # Mbit/J (BS side)
        out["ue_train_mw"].append(float(np.mean(oh)) * rho * cfg.UE_RX_POWER_W * 1e3)  # mW
        for k, a in (("keep", KEEP), ("predict", PREDICT), ("search", SEARCH), ("hier", HIER)):
            out[k].append(0.0 if oracle else float(np.mean(acts == a)))
    return {k: np.array(v) for k, v in out.items()}
