"""
Option 1 — validation-based agent selection.

For every trained agent, evaluate the greedy policy on the full validation set
(VAL_SEEDS, disjoint from TEST_SEEDS). Per scenario (and architecture), the
agent with the highest validation reward is the one that would be deployed;
we report ITS test performance. Test episodes are never used for selection.

  python -m experiments.select_agents [ddqn|ddqn_gru]
"""

import os, sys, json
from pathlib import Path
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg
from experiments.run_paper import SCENARIOS, VAL_SEEDS, OUT


def _val_job(args):
    import torch
    torch.set_num_threads(1)
    from src.baselines import run_policy
    from experiments.run_paper import make_policy
    sub, f = args
    r = json.loads(Path(f).read_text())
    pol = make_policy(r, OUT / "ckpt" / f"{Path(f).stem}.pt")
    ov = dict(SCENARIOS[r["scenario"]]["override"], REWARD_BETA=r["beta"])
    v = run_policy(pol, ov, VAL_SEEDS)
    return f, float(v["reward"].mean())


def main(sub="ddqn"):
    files = sorted(str(f) for f in (OUT / sub).glob(f"*_b{cfg.REWARD_BETA:g}_s*.json"))
    cache = OUT / f"selection_{sub}.json"
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        val = dict(p.map(_val_job, [(sub, f) for f in files]))
    out = {}
    for s in SCENARIOS:
        fs = [f for f in files if Path(f).name.startswith(s + "_")]
        best = max(fs, key=lambda f: val[f])
        r = json.loads(Path(best).read_text())
        out[s] = dict(selected=Path(best).stem, val_reward=val[best],
                      all_val={Path(f).stem: val[f] for f in fs},
                      test={k: float(np.mean(v)) for k, v in r["test"].items()})
        print(f"{s:13s} selected {Path(best).stem}  val {val[best]:.1f}  test R {out[s]['test']['reward']:.1f}")
    cache.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ddqn")
