"""
Formatting-only helper: turns results/final/summary.json (written by the
pre-registered experiments/final_analysis.py) into two extra LaTeX table
bodies.  No new statistics are computed here.

  Paper/tables/tests_body.tex   paired tests (Holm-adjusted)
  Paper/tables/energy_body.tex  energy metrics and action mix
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results/final/summary.json").read_text())
TAB = ROOT / "Paper/tables"
NAME = {"quasi_static": "Quasi-static", "pedestrian": "Pedestrian",
        "cyclist": "Cyclist", "vehicular": "Vehicular"}
VAR = {"MLP": "MLP, mean of 10", "MLP-sel": "MLP, selected",
       "GRU": "GRU, mean of 10", "GRU-sel": "GRU, selected"}


def pfmt(p):
    if p < 1e-3:
        e = f"{p:.0e}".split("e")
        return f"${e[0]}\\!\\times\\!10^{{{int(e[1])}}}$"
    return f"${p:.3f}$"


def verdict(v):
    return {"better": "better", "worse": "worse",
            "no significant difference": "n.s."}[v]


lines = []
for s, d in S.items():
    first = True
    for v, lab in VAR.items():
        t = d["tests"][v]
        sc = f"\\multirow{{4}}{{*}}{{{NAME[s]}}}" if first else ""
        first = False
        lines.append(f"{sc} & {lab} & ${t['diff_pct']:+.2f}\\pm{t['ci']:.2f}$ & "
                     f"{pfmt(t['p'])} & {pfmt(t['p_holm'])} & {verdict(t['verdict'])} \\\\")
    lines.append("\\midrule")
(TAB / "tests_body.tex").write_text("\n".join(lines[:-1]) + "\n")

lines = []
show = [("EBS", "EBS"), ("HBS", "HBS"), ("Predict", "Predict-only"), ("Threshold", "Threshold EBS"),
        ("Escalation", "Escalation rule"), ("MLP", "DDQN-MLP (mean)"), ("GRU-sel", "DDQN-GRU (sel.)"),
        ("Oracle", "Oracle")]
for s, d in S.items():
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{NAME[s]}}}}} \\\\")
    for k, lab in show:
        r = d["policies"][k]
        if k == "Oracle":
            mix = "--"
        elif k == "HBS":
            mix = "HBS every slot"
        else:
            mix = f"{r['keep']*100:.0f} / {r['predict']*100:.0f} / {r['search']*100:.1f}"
        lines.append(f"\\quad {lab} & ${r['tput_eff']:.2f}$ & ${r['ee']:.1f}$ & "
                     f"${r['ue_train_mw']:.2f}$ & {mix} \\\\")
    lines.append("\\midrule")
(TAB / "energy_body.tex").write_text("\n".join(lines[:-1]) + "\n")
print("written")
