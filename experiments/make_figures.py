"""
Build paper figures (vector PDF) and LaTeX tables from results/.

  python -m experiments.make_figures
"""

import os, sys, json
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg
from experiments.run_paper import SCENARIOS, BETA_SWEEP, TEST_SEEDS

RES = ROOT / os.environ.get("RESULTS_DIR", "results")
FIG = ROOT / "Paper" / "figures"
TAB = ROOT / "Paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "grid.linewidth": 0.4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1 = 3.5   # IEEE single-column width (in)
SC = list(SCENARIOS)
SC_SHORT = {"quasi_static": "Quasi-static", "pedestrian": "Pedestrian",
            "cyclist": "Cyclist", "vehicular": "Vehicular"}
# colour-blind-safe (Okabe–Ito) + distinct markers for greyscale print
POL_STYLE = {
    "EBS":       ("#999999", "s"), "HBS": ("#56B4E9", "D"),
    "Predict":   ("#E69F00", "^"), "Periodic": ("#009E73", "v"),
    "Threshold": ("#CC79A7", "o"), "Thr-Pred": ("#F0E442", "P"),
    "DDQN":      ("#D55E00", "*"), "Oracle": ("#000000", None),
    "DDQN-sel":  ("#D55E00", "*"), "GRU": ("#0072B2", "X"), "GRU-sel": ("#0072B2", "X"),
}
POL_LABEL = {"EBS": "EBS (every slot)", "HBS": "HBS (every slot)", "Predict": "Predict-only",
             "Periodic": "Periodic EBS$^\\dagger$", "Threshold": "Threshold EBS$^\\dagger$",
             "Thr-Pred": "Predict + threshold EBS$^\\dagger$", "DDQN": "DDQN (proposed)",
             "DDQN-sel": "DDQN, val.-selected agent$^\\ddagger$", "GRU": "DDQN-GRU (proposed)",
             "GRU-sel": "DDQN-GRU, val.-selected agent$^\\ddagger$"}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def load():
    beta0 = cfg.REWARD_BETA
    ddqn, base = {}, {}
    for f in sorted((RES / "ddqn").glob("*.json")):
        r = json.loads(f.read_text())
        ddqn.setdefault((r["scenario"], r["beta"]), []).append(r)
    global GRU, SEL
    GRU, SEL = {}, {}
    for f in sorted((RES / "ddqn_gru").glob("*.json")) if (RES / "ddqn_gru").exists() else []:
        r = json.loads(f.read_text())
        GRU.setdefault((r["scenario"], r["beta"]), []).append(r)
    for sub in ("ddqn", "ddqn_gru"):
        fp = RES / f"selection_{sub}.json"
        if fp.exists():
            SEL[sub] = json.loads(fp.read_text())
    for f in sorted((RES / "baselines").glob("*.json")):
        r = json.loads(f.read_text())
        base[(r["scenario"], r["beta"])] = r
    return ddqn, base, beta0


def policy_table(scen, beta, ddqn, base):
    """{policy: {metric: (mean, ci), 'episodes': per-episode reward array}}."""
    b = base[(scen, beta)]
    out = {}
    for fam, d in b["families"].items():
        g = d["grid"][d["best"]]
        t = {k: np.array(v) for k, v in g["test"].items()}
        out[fam] = {k: ci95(v) for k, v in t.items()}
        out[fam]["name"] = g["name"]
        out[fam]["_ep"] = t["reward"]
    runs = ddqn.get((scen, beta), [])
    if runs:
        per_seed = {k: [np.mean(r["test"][k]) for r in runs] for k in runs[0]["test"]}
        out["DDQN"] = {k: ci95(v) for k, v in per_seed.items()}
        out["DDQN"]["name"] = f"DDQN ({len(runs)} seeds)"
        out["DDQN"]["_ep"] = np.mean([r["test"]["reward"] for r in runs], axis=0)
        out["DDQN"]["_seed_r"] = np.array(per_seed["reward"])
    def _add(key, runs):
        per_seed = {k: [np.mean(r["test"][k]) for r in runs] for k in runs[0]["test"]}
        out[key] = {k: ci95(v) for k, v in per_seed.items()}
        out[key]["name"] = f"{len(runs)} seeds"
        out[key]["_ep"] = np.mean([r["test"]["reward"] for r in runs], axis=0)

    def _add_sel(key, sub, runs):
        if sub not in SEL or scen not in SEL[sub] or beta != cfg.REWARD_BETA:
            return
        tag = SEL[sub][scen]["selected"]
        r = next(x for x in runs if f"{x['scenario']}_b{x['beta']:g}_s{x['seed']}" == tag)
        out[key] = {k: (float(np.mean(v)), 0.0) for k, v in r["test"].items()}
        out[key]["name"] = tag
        out[key]["_ep"] = np.array(r["test"]["reward"])

    if runs:
        _add_sel("DDQN-sel", "ddqn", runs)
    gr = GRU.get((scen, beta), [])
    if gr:
        _add("GRU", gr)
        _add_sel("GRU-sel", "ddqn_gru", gr)
    o = {k: np.array(v) for k, v in b["oracle"].items()}
    out["Oracle"] = {k: ci95(v) for k, v in o.items()}
    out["Oracle"]["_ep"] = o["reward"]
    return out


# ─── Fig. 2: learning curves ─────────────────────────────────────────────────

def fig_learning(ddqn, base, beta0):
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    ls = ["-", "--", "-.", ":"]
    for i, s in enumerate(SC):
        runs = ddqn.get((s, beta0), [])
        if not runs:
            continue
        from src.baselines import run_policy
        from experiments.run_paper import VAL_SEEDS
        orc = run_policy(None, SCENARIOS[s]["override"], VAL_SEEDS[:20], oracle=True)["reward"].mean()
        ep = np.array([c[0] for c in runs[0]["val_curve"]])
        Y = np.array([[c[1] for c in r["val_curve"]] for r in runs]) / orc
        m = Y.mean(0)
        h = stats.t.ppf(0.975, len(Y) - 1) * Y.std(0, ddof=1) / np.sqrt(len(Y))
        ax.plot(ep, m, ls[i], color="k", label=SC_SHORT[s])
        ax.fill_between(ep, m - h, m + h, color="0.6", alpha=0.35, lw=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Validation reward / oracle reward")
    ax.grid(alpha=0.4)
    ax.legend(loc="lower right", ncol=2, frameon=False)
    fig.savefig(FIG / "learning_curves.pdf")
    plt.close(fig)


# ─── Fig. 3: normalised reward per scenario ──────────────────────────────────

def fig_reward_bars(ddqn, base, beta0):
    pols = ["EBS", "HBS", "Predict", "Periodic", "Threshold", "Thr-Pred", "DDQN", "GRU"]
    if not GRU:
        pols = pols[:-1]
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    w = 0.8 / len(pols)
    for j, p in enumerate(pols):
        ms, hs = [], []
        for s in SC:
            t = policy_table(s, beta0, ddqn, base)
            if p not in t:
                ms.append(np.nan); hs.append(0); continue
            orc = t["Oracle"]["reward"][0]
            ms.append(t[p]["reward"][0] / orc)
            hs.append(t[p]["reward"][1] / orc if p in ("DDQN", "GRU") else 0.0)
        x = np.arange(len(SC)) + (j - (len(pols) - 1) / 2) * w
        col = POL_STYLE[p][0]
        ax.bar(x, ms, w, yerr=hs, color=col, edgecolor="k", linewidth=0.3,
               hatch="///" if p == "DDQN" else ("xxx" if p == "GRU" else None), error_kw=dict(lw=0.5, capsize=1),
               label=POL_LABEL[p])
    ax.set_xticks(np.arange(len(SC)))
    ax.set_xticklabels([SC_SHORT[s] for s in SC])
    ax.set_ylabel("Reward / oracle reward")
    ax.set_ylim(0.2, 1.0)
    ax.grid(axis="y", alpha=0.4)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.savefig(FIG / "reward_bars.pdf")
    plt.close(fig)


# ─── Fig. 4: SE–overhead trade-off (pedestrian) ──────────────────────────────

def fig_tradeoff(ddqn, base, beta0, scen="pedestrian"):
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    b = base[(scen, beta0)]
    for fam in ["Periodic", "Threshold", "Thr-Pred", "EBS", "HBS", "Predict"]:
        g = b["families"][fam]["grid"]
        oh = [np.mean(x["test"]["overhead"]) for x in g]
        se = [np.mean(x["test"]["se"]) for x in g]
        o = np.argsort(oh)
        col, mk = POL_STYLE[fam]
        ax.plot(np.array(oh)[o], np.array(se)[o], "-" if len(g) > 1 else "",
                marker=mk, ms=3.5, color=col, mec="k", mew=0.3,
                label=POL_LABEL[fam].replace("$^\\dagger$", ""))
    offs = {0.05: (5, -9), 0.1: (-4, 8), 0.2: (3, -11), 0.4: (-8, 7), 0.8: (5, 4)}
    first = True
    for beta in sorted({beta0, *BETA_SWEEP}):
        runs = ddqn.get((scen, beta), [])
        if not runs:
            continue
        oh = np.array([np.mean(r["test"]["overhead"]) for r in runs])
        se = np.array([np.mean(r["test"]["se"]) for r in runs])
        ax.plot(oh, se, ".", ms=2.5, color=POL_STYLE["DDQN"][0], alpha=0.6,
                label="DDQN, individual agents" if first else None)
        ax.plot(oh.mean(), se.mean(), "*", ms=8, color=POL_STYLE["DDQN"][0], mec="k", mew=0.4,
                label="DDQN, mean over agents" if first else None)
        ax.annotate(f"$\\beta$={beta:g}", (oh.mean(), se.mean()), xytext=offs.get(beta, (4, 4)),
                    textcoords="offset points", fontsize=6)
        first = False
    orc = np.mean(b["oracle"]["se"])
    ax.axhline(orc, color="k", lw=0.6, ls=":", label="Oracle (zero overhead)")
    ax.set_xscale("log")
    ax.set_xlim(2.5e-3, 1.3)
    ax.set_ylim(4.12, 4.6)
    ax.set_xlabel("Mean beam-training overhead $\\bar{o}$ (fraction of a full sweep)")
    ax.set_ylabel("Mean SE (bit/s/Hz)")
    ax.grid(alpha=0.4, which="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2, fontsize=6)
    fig.savefig(FIG / "tradeoff_pedestrian.pdf")
    plt.close(fig)


# ─── Fig. 5: DDQN action mix + blockage-conditioned behaviour ────────────────

def _rollout(scen, seed, beta, ep_seed):
    import torch
    from src.agent.dqn_agent import DoubleDQNAgent
    from src.env.beam_env import BeamManagementEnv
    ag = DoubleDQNAgent(state_size=cfg.STATE_SIZE, action_size=cfg.ACTION_SIZE,
                        hidden_sizes=cfg.HIDDEN_SIZES, device="cpu")
    ag.load(str(RES / "ckpt" / f"{scen}_b{beta:g}_s{seed}.pt"))
    env = BeamManagementEnv(dict(SCENARIOS[scen]["override"], REWARD_BETA=beta), seed=ep_seed)
    obs, _ = env.reset()
    for _ in range(cfg.MAX_EPISODE_STEPS):
        with torch.no_grad():
            a = int(ag.q_net(torch.as_tensor(obs).unsqueeze(0)).argmax(1))
        obs, *_ = env.step(a)
    return env


def fig_actions(ddqn, beta0, n_eps=40):
    """Action shares overall and conditioned on the LOS-blockage state."""
    rows = []
    for s in SC:
        runs = ddqn.get((s, beta0), [])
        if not runs:
            continue
        acts, blk = [], []
        for r in runs[:5]:
            for e in TEST_SEEDS[:n_eps]:
                env = _rollout(s, r["seed"], beta0, e)
                acts += env.action_log; blk += env.blocked_log
        acts, blk = np.array(acts), np.array(blk)
        share = [np.mean(acts == a) for a in range(3)]
        trans = np.r_[False, blk[1:] & ~blk[:-1]]          # blockage onset slots
        nxt = np.r_[trans[:-1], False]
        rows.append((s, share, np.mean(acts[~blk] == 2), np.mean(acts[blk] == 2),
                     np.mean(acts[trans | np.roll(trans, 1)] == 2) if trans.any() else np.nan))
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for a, (lab, col, hat) in enumerate([("Keep", "#FFFFFF", ""), ("Predict", "#BBBBBB", "..."),
                                         ("Search", "#555555", "")]):
        v = np.array([r[1][a] for r in rows])
        ax.bar(x, v, 0.55, bottom=bottom, color=col, edgecolor="k", lw=0.4, hatch=hat, label=lab)
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([SC_SHORT[r[0]] for r in rows])
    ax.set_ylabel("Share of slots")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
    fig.savefig(FIG / "action_mix.pdf")
    plt.close(fig)
    return rows


# ─── Fig. 5b: learned policy structure vs. observed SNR drop ─────────────────

def fig_policy(ddqn, beta0, n_agents=5, n_eps=20):
    import torch
    from src.agent.dqn_agent import DoubleDQNAgent
    from src.env.beam_env import BeamManagementEnv
    edges = np.array([-99, 0.5, 1.5, 2.5, 4, 6, 10, 99])
    centers = ["$\\leq$0.5", "1", "2", "3", "5", "8", "$>$10"]
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.75), sharey=True)
    ls = ["-", "--", "-.", ":"]
    mk = ["o", "s", "^", "D"]
    out = {}
    for i, s in enumerate(SC):
        D, A = [], []
        for r in ddqn.get((s, beta0), [])[:n_agents]:
            ag = DoubleDQNAgent(state_size=cfg.STATE_SIZE, action_size=cfg.ACTION_SIZE,
                                hidden_sizes=cfg.HIDDEN_SIZES, device="cpu")
            ag.load(str(RES / "ckpt" / f"{s}_b{beta0:g}_s{r['seed']}.pt"))
            for e in TEST_SEEDS[:n_eps]:
                env = BeamManagementEnv(SCENARIOS[s]["override"], seed=e)
                obs, _ = env.reset()
                for _ in range(cfg.MAX_EPISODE_STEPS):
                    with torch.no_grad():
                        a = int(ag.q_net(torch.as_tensor(obs).unsqueeze(0)).argmax(1))
                    D.append(obs[4] * cfg.DROP_NORM_DB); A.append(a)
                    obs, *_ = env.step(a)
        D, A = np.array(D), np.array(A)
        idx = np.digitize(D, edges) - 1
        pp = [np.mean(A[idx == k] == 1) for k in range(len(centers))]
        ps = [np.mean(A[idx == k] == 2) for k in range(len(centers))]
        out[s] = dict(p_predict=pp, p_search=ps)
        x = np.arange(len(centers))
        axs[0].plot(x, pp, ls[i], marker=mk[i], ms=2.5, color="k", label=SC_SHORT[s])
        axs[1].plot(x, ps, ls[i], marker=mk[i], ms=2.5, color="k")
    for ax in axs:
        ax.set_xticks(np.arange(len(centers))); ax.set_xticklabels(centers, fontsize=6)
        ax.grid(alpha=0.4)
    fig.supxlabel("SNR drop since last sweep (dB)", fontsize=8, y=-0.1)
    axs[0].set_ylabel("Action probability")
    axs[0].set_title("Predict", fontsize=8); axs[1].set_title("Search", fontsize=8)
    axs[1].legend(*axs[0].get_legend_handles_labels(), loc="upper left", frameon=False, fontsize=6)
    fig.savefig(FIG / "policy_structure.pdf")
    plt.close(fig)
    (RES / "policy_structure.json").write_text(json.dumps(out, indent=1))


# ─── Fig. 6: example SNR trace (vehicular) ───────────────────────────────────

def fig_trace(ddqn, beta0, scen="vehicular"):
    runs = ddqn.get((scen, beta0), [])
    if not runs:
        return
    # pick a test episode with LOS and at least one blockage event
    from src.env.beam_env import BeamManagementEnv
    ep = None
    for e in TEST_SEEDS:
        env = _rollout(scen, runs[0]["seed"], beta0, e)
        if env.channel.los and 0.1 < np.mean(env.blocked_log) < 0.4:
            ep = env; break
    if ep is None:
        return
    t = np.arange(1, len(ep.sinr_log) + 1) * cfg.SIM_TIMESTEP_S
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    blk = np.array(ep.blocked_log)
    ax.fill_between(t, -20, 45, where=blk, color="0.88", step="mid", lw=0, label="LOS blocked")
    ax.plot(t, ep.best_log, color="k", lw=0.7, ls=":", label="Oracle beam")
    ax.plot(t, ep.sinr_log, color=POL_STYLE["DDQN"][0], lw=0.8, label="DDQN serving beam")
    acts = np.array(ep.action_log)
    s = np.array(ep.sinr_log)
    ax.plot(t[acts == 2], s[acts == 2], "v", ms=2.5, color="k", label="Search")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("SNR (dB)")
    lo = min(np.percentile(s, 1), np.percentile(ep.best_log, 1)) - 3
    ax.set_ylim(lo, max(ep.best_log) + 3)
    ax.set_xlim(0, t[-1])
    ax.grid(alpha=0.4)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, columnspacing=0.8)
    fig.savefig(FIG / "trace_vehicular.pdf")
    plt.close(fig)


# ─── Tables ──────────────────────────────────────────────────────────────────

def fmt(m, h, d=2):
    return f"${m:.{d}f} \\pm {h:.{d}f}$" if h > 0 else f"${m:.{d}f}$"


def tables(ddqn, base, beta0):
    pols = ["EBS", "HBS", "Predict", "Periodic", "Threshold", "Thr-Pred",
            "DDQN", "DDQN-sel", "GRU", "GRU-sel", "Oracle"]
    lab = dict(POL_LABEL, Oracle="Oracle (genie)")
    lines = []
    summary = {}
    for s in SC:
        t = policy_table(s, beta0, ddqn, base)
        orc = t["Oracle"]["reward"][0]
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{SCENARIOS[s]['label']}}}}} \\\\")
        best_bl = max((p for p in ["Periodic", "Threshold", "Thr-Pred", "Predict", "HBS", "EBS"]),
                      key=lambda p: t[p]["reward"][0])
        for p in pols:
            if p not in t:
                continue
            r = t[p]
            name = lab[p]
            if p in ("Periodic", "Threshold", "Thr-Pred"):
                name += " " + r["name"][r["name"].find("("):].replace("δ", "$\\delta$")
            k = 1.0 if p in ("DDQN", "GRU") else 0.0   # CI only across independently trained agents
            cells = [fmt(r["reward"][0] / orc * 100, k * r["reward"][1] / orc * 100, 1),
                     fmt(r["se"][0], k * r["se"][1]),
                     fmt(r["overhead"][0] * 100, k * r["overhead"][1] * 100, 1),
                     fmt(r["outage"][0] * 100, k * r["outage"][1] * 100, 1),
                     fmt(r["aligned"][0] * 100, k * r["aligned"][1] * 100, 1)]
            if p in ("DDQN", "GRU", "DDQN-sel", "GRU-sel"):
                name = "\\textbf{" + name + "}"
            lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        summary[s] = {p: {k: t[p][k] for k in ("reward", "se", "overhead", "outage", "aligned", "keep", "predict", "search")}
                      for p in t}
        summary[s]["_best_name"] = t[best_bl]["name"]
        summary[s]["_oracle_reward"] = orc
        summary[s]["_best_baseline"] = best_bl
        for v in ("DDQN", "DDQN-sel", "GRU", "GRU-sel"):
            if v in t:
                # paired per-episode difference (variant − best tuned baseline), in % of oracle
                d = (t[v]["_ep"] - t[best_bl]["_ep"]) / orc * 100
                summary[s][f"_{v}_diff_pct"] = ci95(d)
                summary[s][f"_{v}_p"] = float(stats.ttest_rel(t[v]["_ep"], t[best_bl]["_ep"]).pvalue)
                summary[s][f"_{v}_pct_oracle"] = t[v]["reward"][0] / orc * 100
        if "DDQN" in t:
            summary[s]["_ddqn_vs_ebs_pct"] = 100 * (t["DDQN"]["reward"][0] / t["EBS"]["reward"][0] - 1)
    lines = lines[:-1]
    body = "\n".join(lines).replace("$^\\dagger$ (", "$^\\dagger$ (")
    (TAB / "results_body.tex").write_text(body + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def main():
    ddqn, base, beta0 = load()
    print("DDQN groups:", {k: len(v) for k, v in ddqn.items()})
    fig_learning(ddqn, base, beta0)
    fig_reward_bars(ddqn, base, beta0)
    fig_tradeoff(ddqn, base, beta0)
    summary = tables(ddqn, base, beta0)
    if os.environ.get("QUICK"):
        return
    rows = fig_actions(ddqn, beta0)
    fig_policy(ddqn, beta0)
    fig_trace(ddqn, beta0)
    for r in rows:
        print(f"{r[0]:13s} K/P/S {np.round(r[1], 3)}  P(S|LOS ok)={r[2]:.3f}  P(S|blocked)={r[3]:.3f}  P(S|onset)={r[4]:.3f}")
    for s, v in summary.items():
        print(s, {k: v[k] for k in v if k.startswith("_")})
    (RES / "action_rows.json").write_text(json.dumps(
        [dict(scen=r[0], share=list(map(float, r[1])), p_search_clear=float(r[2]),
              p_search_blocked=float(r[3]), p_search_onset=float(r[4])) for r in rows], indent=1))


if __name__ == "__main__":
    main()
