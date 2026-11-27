"""
Final evaluation, following Notes/analysis_protocol.md (fixed beforehand).

  * Every baseline parameter is tuned on VAL_FINAL (100 fresh episodes).
  * Every trained agent is scored on VAL_FINAL (for selection) and on
    TEST_FINAL (300 fresh episodes, never used before).
  * Results are written to results/final/. Analysis: experiments/final_analysis.py

  python -m experiments.final_eval
"""

import os, sys, json, time
from pathlib import Path
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg
from experiments.run_paper import SCENARIOS, OUT, make_policy, _summ

VAL_FINAL = list(range(910_000, 910_100))
TEST_FINAL = list(range(700_000, 700_300))
FIN = OUT / "final"
INF = float("inf")


def families():
    from src.baselines import Fixed, Periodic, Threshold, Escalation, PeriodicPredict
    from src.env.beam_env import KEEP, PREDICT, SEARCH, HIER
    return {
        "EBS":       lambda: [Fixed(SEARCH, "EBS")],
        "HBS":       lambda: [Fixed(HIER, "HBS")],
        "Predict":   lambda: [Fixed(PREDICT, "Predict-only")],
        "Periodic":  lambda: [Periodic(p) for p in (2, 5, 10, 25, 50, 100, 250)],
        "Threshold": lambda: [Threshold(d, KEEP) for d in (1, 2, 3, 6, 10, 15, 20, 30)],
        "Thr-Pred":  lambda: [Threshold(d, PREDICT) for d in (3, 6, 10, 15, 20, 30, 50)],
        "Escalation": lambda: [Escalation(d1, d2) for d1 in (1, 2, 3, 6)
                               for d2 in (3, 6, 10, 15, 20, 30, INF) if d2 > d1],
        "PerPred":   lambda: [PeriodicPredict(K, d) for K in (5, 10, 25, 50)
                              for d in (3, 6, 10, 15, 20)],
    }


def baseline_job(job):
    from src.baselines import run_policy
    scen, fam = job
    path = FIN / "baselines" / f"{scen}_{fam}.json"
    if path.exists():
        return f"{scen}/{fam}", "cached"
    ov = SCENARIOS[scen]["override"]
    pols = families()[fam]()
    grid = []
    for p in pols:
        v = run_policy(p, ov, VAL_FINAL)
        grid.append(dict(name=p.name, val_reward=float(v["reward"].mean()),
                         val_se=float(v["se"].mean()), val_overhead=float(v["overhead"].mean())))
    best = int(np.argmax([g["val_reward"] for g in grid]))
    # test: the validation-selected parameter (all grid points for the pedestrian trade-off plot)
    for i, p in enumerate(pols):
        if i == best or scen == "pedestrian":
            grid[i]["test"] = _summ(run_policy(p, ov, TEST_FINAL))
    res = dict(scenario=scen, family=fam, best=best, grid=grid,
               best_on_grid_edge=(len(grid) > 1 and best in (0, len(grid) - 1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return f"{scen}/{fam}", f"best={grid[best]['name']}"


def oracle_job(scen):
    from src.baselines import run_policy
    path = FIN / "baselines" / f"{scen}_Oracle.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ov = SCENARIOS[scen]["override"]
        path.write_text(json.dumps(dict(
            val=_summ(run_policy(None, ov, VAL_FINAL, oracle=True)),
            test=_summ(run_policy(None, ov, TEST_FINAL, oracle=True)))))
    return f"{scen}/Oracle", "done"


def agent_job(fpath):
    import torch
    torch.set_num_threads(1)
    from src.baselines import run_policy
    r = json.loads(Path(fpath).read_text())
    arch = r.get("arch", "mlp")
    tag = f"{arch}_{r['scenario']}_b{r['beta']:g}_s{r['seed']}"
    path = FIN / "agents" / f"{tag}.json"
    if path.exists():
        return tag, "cached"
    ckpt = r.get("ckpt", str(OUT / "ckpt" / f"{r['scenario']}_b{r['beta']:g}_s{r['seed']}.pt"))
    ov = dict(SCENARIOS[r["scenario"]]["override"], REWARD_BETA=r["beta"])
    pol = make_policy(r, ckpt)
    v = run_policy(pol, ov, VAL_FINAL)
    t = run_policy(pol, ov, TEST_FINAL)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(arch=arch, scenario=r["scenario"], beta=r["beta"], seed=r["seed"],
                                    val_reward=float(v["reward"].mean()), test=_summ(t))))
    return tag, f"val {v['reward'].mean():.1f} test {t['reward'].mean():.1f}"


def main():
    jobs_b = [(s, f) for s in SCENARIOS for f in families()]
    agents = sorted(str(f) for f in (OUT / "ddqn").glob("*.json"))
    agents += sorted(str(f) for f in (OUT / "ddqn_gru").glob("*.json"))
    n = int(os.environ.get("NPROC", os.cpu_count() or 4))
    t0 = time.time()
    with Pool(n) as pool:
        for tag, msg in pool.imap_unordered(oracle_job, list(SCENARIOS)):
            print(f"[oracle] {tag}: {msg}", flush=True)
        # big pedestrian grids first for load balance
        jobs_b.sort(key=lambda j: (j[0] != "pedestrian", j[1] not in ("Escalation", "PerPred")))
        for tag, msg in pool.imap_unordered(baseline_job, jobs_b):
            print(f"[baseline] {tag}: {msg}", flush=True)
        for i, (tag, msg) in enumerate(pool.imap_unordered(agent_job, agents), 1):
            print(f"[agent {i}/{len(agents)}] {tag}: {msg}", flush=True)
    print(f"FINAL EVAL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
