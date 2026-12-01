"""Compare body-hormone runs written by scripts/embodied_multiseed.py.

Expects <dir>/<condition>/seed*.json(.xz) with conditions
  off          HORMONE_GAIN 0 throughout
  on           HORMONE_GAIN > 0 throughout
  acute_off    as on, hormone switched off at --cut (evolved bodies lose the signal)
  clamp        (optional) as on, modulating level held at a constant from tick 0
  acute_clamp  (optional) as on, level held at a constant from --cut (keeps the mean gain,
               removes its dynamics)
Chronic comparisons use ticks (--late, --cut]; acute ones use (--cut, end].

Besides the ecology metrics of sense_ablation_analyze.window_stats, reports hormone level H
(mean, spread across organisms), its rank correlation with energy across organisms, and the share
of cells whose u is positive (excited by the hormone) and whose v is positive (secreting).

Usage: uv run python scripts/hormone_analyze.py --dir results/hormone/uniform [--late 30000] [--cut 50000]
       [--cond NAME=PATH ...]   (add or replace a condition dir, e.g. on=results/hormone_state/uniform/meal_on)
Writes <dir>/summary.json (or --out) and prints mean +- s.e. over seeds with paired diffs. Acute
comparisons are skipped when no acute condition is present.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sense_ablation_analyze import load, paired, summarize, window_stats  # noqa: E402
from src.embodied import build_organism  # noqa: E402
from src.genome import Genome  # noqa: E402


def spearman(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cell_signs(rec):
    v = np.asarray(rec["dna"], np.float32)
    g = Genome(W=v[:12].reshape(3, 4).copy(), b=v[12:15].copy(), sigma=float(rec["sigma"]))
    o = build_organism(0, g, 0.0, 0.0, 0.0)
    return float((o.u > 0).mean()), float((o.v > 0).mean())


def hormone_stats(run, t_lo, t_hi, rng):
    snaps = [s for s in run["snaps"] if t_lo < s["tick"] <= t_hi]
    orgs = [o for s in snaps for o in s["orgs"]]
    h = np.array([o["hormone"] for o in orgs])
    e = np.array([o["energy"] for o in orgs])
    sample = [orgs[i] for i in rng.choice(len(orgs), size=min(60, len(orgs)), replace=False)]
    signs = np.array([cell_signs(o) for o in sample])
    return dict(
        H=float(h.mean()),
        H_sd=float(np.mean([np.std([o["hormone"] for o in s["orgs"]]) for s in snaps])),
        rho_H_energy=spearman(h, e),
        u_pos=float(signs[:, 0].mean()),
        v_pos=float(signs[:, 1].mean()),
    )


def stats(run, t_lo, t_hi, rng):
    return {**window_stats(run, t_lo, t_hi), **hormone_stats(run, t_lo, t_hi, rng)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--late", type=int, default=30000)
    ap.add_argument("--cut", type=int, default=50000)
    ap.add_argument("--cond", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.dir)
    dirs = {p.name: p for p in sorted(root.iterdir()) if p.is_dir()}
    dirs.update({c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in a.cond})
    runs = {name: load(p) for name, p in dirs.items()}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    t_end = runs["on"][seeds[0]]["meta"]["ticks"]
    rng = np.random.default_rng(0)
    res = dict(seeds=seeds, chronic_window=[a.late, a.cut], acute_window=[a.cut, t_end])

    chronic = [c for c in ("off", "on", "clamp") if c in runs]
    acute = [c for c in ("on", "acute_off", "acute_clamp") if c in runs]
    if len(acute) < 2:
        acute = []
    pre = {c: [stats(runs[c][s], a.late, a.cut, rng) for s in seeds] for c in chronic}
    post = {c: [stats(runs[c][s], a.cut, t_end, rng) for s in seeds] for c in acute}
    keys = list(pre["on"][0])
    res["chronic"] = {c: summarize(v) for c, v in pre.items()}
    res["chronic_diff_vs_on"] = {c: {k: paired(pre["on"], pre[c], k) for k in keys
                                     if np.isfinite([r[k] for r in pre["on"] + pre[c]]).all()}
                                 for c in chronic if c != "on"}
    res["acute"] = {c: summarize(v) for c, v in post.items()}
    res["acute_diff_vs_on"] = {c: {k: paired(post["on"], post[c], k) for k in keys
                                   if np.isfinite([r[k] for r in post["on"] + post[c]]).all()}
                               for c in acute if c != "on"}
    with open(Path(a.out) if a.out else root / "summary.json", "w") as f:
        json.dump(res, f, indent=1)

    def show(title, block, diff):
        conds = list(block)
        others = list(diff)
        print(f"\n== {title} ==")
        print(f"{'metric':13s}" + "".join(f"{c:>17s}" for c in conds) + "".join(f"{c + '-on':>24s}" for c in others))
        for k in keys:
            cells = "".join(f"{block[c][k]['mean']:10.3f}±{block[c][k]['se']:6.3f}" for c in conds)
            ds = "".join(f"{diff[c][k]['mean']:+11.3f}±{diff[c][k]['se']:6.3f}({diff[c][k]['n_negative']:2d}-)"
                         if k in diff[c] else f"{'-':>24s}" for c in others)
            print(f"{k:13s}{cells}{ds}")

    print(f"seeds {seeds}")
    show(f"chronic, ticks {a.late}-{a.cut}", res["chronic"], res["chronic_diff_vs_on"])
    if acute:
        show(f"acute, ticks {a.cut}-{t_end}", res["acute"], res["acute_diff_vs_on"])


if __name__ == "__main__":
    main()
