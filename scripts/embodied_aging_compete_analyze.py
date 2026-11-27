"""Summarize competition assays from scripts/embodied_aging_compete.py.

Usage: uv run python scripts/embodied_aging_compete_analyze.py results/embodied_aging_compete

Per run: selection coefficient s = OLS slope of logit(n_A / (n_A + n_B)) per 1000 ticks (snapshots
until either type is lost), s per generation (generation time = ticks * mean population / births),
final frequency of A, and mean damage of A and B over the assay. Condition rows are mean +/- s.e.
over seeds; each contrast is compared with the neutral-marker contrast by Welch's t.
Writes <root>/summary.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embodied_aging_analyze import mse, welch  # noqa: E402


def run_metrics(path):
    d = json.load(open(path))
    xs, ys = [], []
    for s in d["snaps"]:
        a, b = s["A"]["n"], s["B"]["n"]
        if a == 0 or b == 0:
            break
        xs.append(s["tick"] / 1000)
        ys.append(math.log(a / b))
    s_k = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else math.nan
    pops = [s["A"]["n"] + s["B"]["n"] + s["other"]["n"] for s in d["snaps"]]
    ticks = d["meta"]["ticks"]
    gen_time = ticks * float(np.mean(pops)) / max(sum(d["births"].values()), 1)
    last = d["snaps"][-1]

    def mean_dmg(t):
        v = [s[t]["damage"] for s in d["snaps"] if s[t]["damage"] is not None]
        return float(np.mean(v)) if v else math.nan

    return dict(
        s_per_1k=s_k,
        s_per_gen=s_k * gen_time / 1000,
        gen_time=gen_time,
        freq_a_end=last["A"]["n"] / max(last["A"]["n"] + last["B"]["n"], 1),
        dmg_a=mean_dmg("A"),
        dmg_b=mean_dmg("B"),
    )


def main():
    root = Path(sys.argv[1])
    summary, runs = {}, {}
    for sdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for cdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            key = f"{sdir.name}/{cdir.name}"
            runs[key] = [run_metrics(f) for f in sorted(cdir.glob("seed*.json"))]
            summary[key] = {k: mse([r[k] for r in runs[key]]) for k in runs[key][0]}
    print(f"{'condition':24s} {'n':>2s} {'s/1k ticks':>16s} {'s/gen':>16s} {'freqA end':>8s} "
          f"{'dmg A':>6s} {'dmg B':>6s} {'t vs neutral':>12s}")
    for key, rs in runs.items():
        sm = summary[key]
        neutral = key.split("/")[0] + "/neutral"
        tv = ""
        if neutral in runs and key != neutral:
            t, df = welch([r["s_per_1k"] for r in rs], [r["s_per_1k"] for r in runs[neutral]])
            tv = f"{t:+.2f} (df {df:.0f})"
        print(f"{key:24s} {len(rs):2d} {sm['s_per_1k'][0]:+8.3f}±{sm['s_per_1k'][1]:.3f} "
              f"{sm['s_per_gen'][0]:+8.4f}±{sm['s_per_gen'][1]:.4f} {sm['freq_a_end'][0]:8.3f} "
              f"{sm['dmg_a'][0]:6.3f} {sm['dmg_b'][0]:6.3f} {tv:>12s}")
    with open(root / "summary.json", "w") as f:
        json.dump(dict(summary=summary, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
