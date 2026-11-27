"""
Final analysis exactly as specified in Notes/analysis_protocol.md.

  python -m experiments.final_analysis

Outputs:
  results/final/summary.json            all numbers quoted in the paper
  Paper/tables/results_body.tex         Table III body (final test set)
  Paper/figures/reward_bars.pdf         normalized reward per scenario
  Paper/figures/tradeoff_pedestrian.pdf SE–overhead plane (final test set)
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
from experiments.run_paper import SCENARIOS, OUT
from experiments.make_figures import ci95, W1, SC, SC_SHORT, FIG, TAB  # noqa: F401 (also sets rcParams)

FIN = OUT / "final"
FAMS = ["EBS", "HBS", "Predict", "Periodic", "Threshold", "Thr-Pred", "Escalation", "PerPred"]
LABEL = {
    "EBS": "EBS (every slot)", "HBS": "HBS (every slot)", "Predict": "Predict-only",
    "Periodic": "Periodic EBS$^\\dagger$", "Threshold": "Threshold EBS$^\\dagger$",
    "Thr-Pred": "Predict + threshold EBS$^\\dagger$",
    "Escalation": "Escalation rule$^\\dagger$", "PerPred": "Periodic-Predict + threshold$^\\dagger$",
    "MLP": "DDQN-MLP, mean of 10", "MLP-sel": "DDQN-MLP, selected$^\\ddagger$",
    "GRU": "DDQN-GRU, mean of 10", "GRU-sel": "DDQN-GRU, selected$^\\ddagger$",
    "Oracle": "Oracle (genie)",
}
COL = {"EBS": "#999999", "HBS": "#56B4E9", "Predict": "#E69F00", "Periodic": "#009E73",
       "Threshold": "#CC79A7", "Thr-Pred": "#F0E442", "Escalation": "#882255", "PerPred": "#44AA99",
       "MLP": "#D55E00", "GRU": "#0072B2"}
MK = {"EBS": "s", "HBS": "D", "Predict": "^", "Periodic": "v", "Threshold": "o", "Thr-Pred": "P",
      "Escalation": "h", "PerPred": "<"}
VARIANTS = ["MLP", "MLP-sel", "GRU", "GRU-sel"]
METRICS = ("reward", "se", "overhead", "outage", "aligned", "keep", "predict", "search",
           "tput_eff", "ee", "ue_train_mw")


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, adj, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def load_scenario(s):
    out = {}
    for fam in FAMS:
        r = json.loads((FIN / "baselines" / f"{s}_{fam}.json").read_text())
        g = r["grid"][r["best"]]
        t = {k: np.array(v) for k, v in g["test"].items()}
        out[fam] = dict(ep=t, name=g["name"], edge=r["best_on_grid_edge"])
    o = json.loads((FIN / "baselines" / f"{s}_Oracle.json").read_text())
    out["Oracle"] = dict(ep={k: np.array(v) for k, v in o["test"].items()}, name="Oracle")
    for arch, key in (("mlp", "MLP"), ("gru", "GRU")):
        ag = [json.loads(f.read_text()) for f in sorted((FIN / "agents").glob(f"{arch}_{s}_b{cfg.REWARD_BETA:g}_s*.json"))]
        if not ag:
            continue
        per_seed = {k: np.array([np.mean(a["test"][k]) for a in ag]) for k in METRICS}
        out[key] = dict(seed=per_seed, n=len(ag),
                        ep={k: np.mean([a["test"][k] for a in ag], axis=0) for k in METRICS})
        sel = max(ag, key=lambda a: a["val_reward"])
        out[key + "-sel"] = dict(ep={k: np.array(sel["test"][k]) for k in METRICS},
                                 name=f"seed {sel['seed']}", seed_id=sel["seed"])
    return out


def main():
    data = {s: load_scenario(s) for s in SC}
    summary, pv = {}, {}
    for s in SC:
        d = data[s]
        orc = d["Oracle"]["ep"]["reward"].mean()
        ref = max(FAMS, key=lambda f: d[f]["ep"]["reward"].mean())     # favours the baselines
        summary[s] = dict(oracle_reward=float(orc), reference=ref, reference_name=d[ref]["name"],
                          policies={}, tests={})
        for p in FAMS + VARIANTS + ["Oracle"]:
            if p not in d:
                continue
            e = d[p]
            summary[s]["policies"][p] = dict(
                name=e.get("name", p), edge=e.get("edge", False),
                **{k: float(e["ep"][k].mean()) for k in METRICS},
                reward_pct=float(e["ep"]["reward"].mean() / orc * 100),
                **({f"{k}_ci": ci95(e["seed"][k])[1] for k in METRICS} if "seed" in e else {}),
                **({"reward_pct_ci": ci95(e["seed"]["reward"] / orc * 100)[1],
                    "reward_pct_seed_min": float(e["seed"]["reward"].min() / orc * 100),
                    "reward_pct_seed_max": float(e["seed"]["reward"].max() / orc * 100)} if "seed" in e else {}))
        for v in VARIANTS:
            if v not in d:
                continue
            diff = (d[v]["ep"]["reward"] - d[ref]["ep"]["reward"]) / orc * 100
            m, h = ci95(diff)
            p = float(stats.ttest_rel(d[v]["ep"]["reward"], d[ref]["ep"]["reward"]).pvalue)
            summary[s]["tests"][v] = dict(diff_pct=m, ci=h, p=p)
            pv[(s, v)] = p
    adj = holm(pv)
    for (s, v), pa in adj.items():
        t = summary[s]["tests"][v]
        t["p_holm"] = pa
        t["verdict"] = ("better" if pa < 0.05 and t["diff_pct"] > 0 else
                        "worse" if pa < 0.05 and t["diff_pct"] < 0 else "no significant difference")
    (FIN / "summary.json").write_text(json.dumps(summary, indent=1))

    # ── Table body ──
    lines = []
    for s in SC:
        P = summary[s]["policies"]
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{SCENARIOS[s]['label']}}}}} \\\\")
        for p in FAMS + VARIANTS + ["Oracle"]:
            if p not in P:
                continue
            r = P[p]
            name = LABEL[p]
            if p in ("Periodic", "Threshold", "Thr-Pred", "Escalation", "PerPred"):
                name += " " + r["name"][r["name"].find("("):].replace("δ", "$\\delta$").replace("∞", "$\\infty$")
            if p == summary[s]["reference"]:
                name += " $\\star$"
            if p in VARIANTS:
                name = "\\textbf{" + name + "}"
            c = (lambda k, sc=100, d_=1: f"${r[k] * sc:.{d_}f} \\pm {r[k + '_ci'] * sc:.{d_}f}$"
                 if k + "_ci" in r else f"${r[k] * sc:.{d_}f}$")
            rew = (f"${r['reward_pct']:.1f} \\pm {r['reward_pct_ci']:.1f}$" if "reward_pct_ci" in r
                   else f"${r['reward_pct']:.1f}$")
            lines.append(f"\\quad {name} & {rew} & {c('se', 1, 2)} & {c('overhead')} & "
                         f"{c('outage')} & {c('aligned')} \\\\")
        lines.append("\\midrule")
    (TAB / "results_body.tex").write_text("\n".join(lines[:-1]) + "\n")

    # ── Fig: normalized reward bars ──
    show = ["EBS", "HBS", "Predict", "Periodic", "Threshold", "Escalation", "PerPred", "MLP", "GRU"]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    w = 0.85 / len(show)
    for j, p in enumerate(show):
        ms = [summary[s]["policies"][p]["reward_pct"] / 100 for s in SC]
        hs = [summary[s]["policies"][p].get("reward_pct_ci", 0) / 100 for s in SC]
        x = np.arange(len(SC)) + (j - (len(show) - 1) / 2) * w
        ax.bar(x, ms, w, yerr=hs, color=COL[p], edgecolor="k", linewidth=0.3,
               hatch={"MLP": "///", "GRU": "xxx"}.get(p), error_kw=dict(lw=0.5, capsize=1),
               label=LABEL[p].replace(", mean of 10", " (mean of 10)"))
    ax.set_xticks(np.arange(len(SC))); ax.set_xticklabels([SC_SHORT[s] for s in SC])
    ax.set_ylabel("Reward / oracle reward"); ax.set_ylim(0.1, 1.0); ax.grid(axis="y", alpha=0.4)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=6)
    fig.savefig(FIG / "reward_bars.pdf"); plt.close(fig)

    # ── Fig: SE–overhead trade-off (pedestrian, final test set) ──
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    for fam in ["Periodic", "Threshold", "Escalation", "PerPred", "Thr-Pred", "EBS", "HBS", "Predict"]:
        r = json.loads((FIN / "baselines" / f"pedestrian_{fam}.json").read_text())
        pts = sorted((np.mean(g["test"]["overhead"]), np.mean(g["test"]["se"])) for g in r["grid"])
        if fam in ("Escalation", "PerPred"):       # 2-D grids: plot points + their Pareto front
            xs, ys = zip(*pts)
            ax.plot(xs, ys, MK[fam], ms=2.2, color=COL[fam], alpha=0.5)
            front, best = [], -1
            for x, y in pts:
                if y > best:
                    front.append((x, y)); best = y
            ax.plot(*zip(*front), "-", marker=MK[fam], ms=3, color=COL[fam], mec="k", mew=0.3,
                    label=LABEL[fam].replace("$^\\dagger$", "") + " (front)")
        else:
            ax.plot(*zip(*pts), "-" if len(pts) > 1 else "", marker=MK[fam], ms=3.2, color=COL[fam],
                    mec="k", mew=0.3, label=LABEL[fam].replace("$^\\dagger$", ""))
    offs = {0.05: (5, -9), 0.1: (-4, 8), 0.2: (3, -11), 0.4: (-8, 7), 0.8: (5, 4)}
    first = True
    for beta in (0.05, 0.1, 0.2, 0.4, 0.8):
        ag = [json.loads(f.read_text()) for f in (FIN / "agents").glob(f"mlp_pedestrian_b{beta:g}_s*.json")]
        if not ag:
            continue
        oh = np.array([np.mean(a["test"]["overhead"]) for a in ag])
        se = np.array([np.mean(a["test"]["se"]) for a in ag])
        ax.plot(oh, se, ".", ms=2.5, color=COL["MLP"], alpha=0.6, label="DDQN-MLP agents" if first else None)
        ax.plot(oh.mean(), se.mean(), "*", ms=8, color=COL["MLP"], mec="k", mew=0.4,
                label="DDQN-MLP, mean over agents" if first else None)
        ax.annotate(f"$\\beta$={beta:g}", (oh.mean(), se.mean()), xytext=offs[beta],
                    textcoords="offset points", fontsize=6)
        first = False
    gru = [json.loads(f.read_text()) for f in (FIN / "agents").glob("gru_pedestrian_b0.2_s*.json")]
    if gru:
        ax.plot(np.mean([np.mean(a["test"]["overhead"]) for a in gru]),
                np.mean([np.mean(a["test"]["se"]) for a in gru]), "X", ms=7, color=COL["GRU"],
                mec="k", mew=0.4, label="DDQN-GRU ($\\beta$=0.2), mean")
    orc = json.loads((FIN / "baselines" / "pedestrian_Oracle.json").read_text())
    ax.axhline(np.mean(orc["test"]["se"]), color="k", lw=0.6, ls=":", label="Oracle (zero overhead)")
    ax.set_xscale("log"); ax.set_xlim(5e-4, 1.3); ax.set_ylim(3.7, 4.16)
    ax.set_xlabel("Mean beam-training overhead $\\bar{o}$ (fraction of a full sweep)")
    ax.set_ylabel("Mean SE (bit/s/Hz)"); ax.grid(alpha=0.4, which="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2, fontsize=5.5)
    fig.savefig(FIG / "tradeoff_pedestrian.pdf"); plt.close(fig)

    # ── Console report ──
    for s in SC:
        print(f"\n{s}: reference = {summary[s]['reference_name']}  "
              f"({summary[s]['policies'][summary[s]['reference']]['reward_pct']:.1f}% of oracle)")
        for p, r in summary[s]["policies"].items():
            edge = "  [grid edge]" if r.get("edge") else ""
            print(f"   {p:10s} {r['reward_pct']:6.1f}%  OH {r['overhead']*100:5.1f}%  {r.get('name', '')}{edge}")
        for v, t in summary[s]["tests"].items():
            print(f"   {v:8s} vs ref: {t['diff_pct']:+.2f} ± {t['ci']:.2f} pts  p={t['p']:.2g}  "
                  f"p_holm={t['p_holm']:.2g}  -> {t['verdict']}")


if __name__ == "__main__":
    main()
