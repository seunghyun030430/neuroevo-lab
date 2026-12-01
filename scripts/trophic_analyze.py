"""Trophic structure under the predation rules of experiments/trophic.toml.

Per seed, over the late window (--late, end]:
  snapshots   population; whether body size (log2 cells) and carnivory c split into two clusters
              (two-cluster split maximising the between-class variance, kept only if the smaller
              cluster holds >= 10%, the density dips between the two peaks to <= half the
              lower peak, and, for size, the cluster means differ by >= 2x in cells); share of late snapshots with a split (persistence), small-cluster
              share, size ratio between the cluster means; whether the two size clusters share
              founder lineages (shared: branched within a lineage, not old lineages side by side);
              rank correlation of c with body size
  deaths      kills per 1000 ticks, predation share of deaths, median prey / killer cell ratio,
              share of kills within a factor 2 of PRED_OPT, share of near-equal-size kills
              (cannibalism, ratio 0.8-1.25), share of kills made by the large size cluster's size
              range, killer c minus population c
Under DIET_Q = 0, c is a neutral marker: its splits there are the drift baseline for the
trade-off conditions.

Usage: uv run python scripts/trophic_analyze.py --dir results/trophic [--late 100000] [--base meat1_step]
Writes <dir>/summary.json and prints mean +- s.e. over seeds, with diffs vs --base.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sense_ablation_analyze import load, paired, summarize  # noqa: E402


def split2(x, min_share=0.1, dip=0.5):
    """(share_low, mean_low, mean_high) of the best two-cluster split of x (maximum between-class
    variance), or None unless the smaller cluster holds >= min_share and a kernel density estimate
    of x dips between the two cluster peaks to <= dip x the lower peak (a unimodal or flat
    distribution has no such dip)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 10 or x[-1] - x[0] < 1e-9:
        return None
    cs = np.cumsum(x)
    k = np.arange(1, n)                       # low cluster = x[:k]
    m1 = cs[:-1] / k
    m2 = (cs[-1] - cs[:-1]) / (n - k)
    between = k * (n - k) * (m1 - m2) ** 2
    ok = (k >= min_share * n) & (n - k >= min_share * n)
    if not ok.any():
        return None
    j = int(np.argmax(np.where(ok, between, -1.0)))
    thr = 0.5 * (x[j] + x[j + 1])
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    h = 0.9 * min(x.std(), iqr / 1.34 if iqr > 0 else x.std()) * n ** -0.2
    grid = np.linspace(x[0], x[-1], 256)
    f = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / max(h, 1e-6)) ** 2).sum(1)
    lo, hi = grid <= thr, grid > thr
    if not lo.any() or not hi.any():
        return None
    i1 = np.flatnonzero(lo)[np.argmax(f[lo])]
    i2 = np.flatnonzero(hi)[np.argmax(f[hi])]
    valley = f[i1:i2 + 1].min()
    if valley > dip * min(f[i1], f[i2]):
        return None
    return (j + 1) / n, m1[j], m2[j]


def rankcorr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else 0.0


def carn(diet):
    return 1.0 / (1.0 + np.exp(-np.asarray(diet, float)))


def seed_stats(run, t_lo):
    c = run["meta"]["constants"]
    t_hi = run["meta"]["ticks"]
    snaps = [s for s in run["snaps"] if t_lo < s["tick"] <= t_hi]
    pop, size_split, diet_split, small_share, size_ratio, shared, r_c_size = [], [], [], [], [], [], []
    big_lo = []
    c_pop = []
    for s in snaps:
        o = s["orgs"]
        pop.append(len(o))
        lc = np.log2([r["n_cells"] for r in o])
        cc = carn([r.get("diet", 0.0) for r in o])
        c_pop.append(cc.mean())
        r_c_size.append(rankcorr(cc, lc))
        sp = split2(lc)
        if sp is not None and sp[2] - sp[1] < 1.0:   # cluster means less than 2x apart in cells
            sp = None
        size_split.append(sp is not None)
        if sp is not None:
            share, m1, m2 = sp
            small_share.append(share)
            size_ratio.append(2 ** (m2 - m1))
            cut = np.sort(lc)[int(round(share * len(lc))) - 1]
            large = {r["root"] for r, v in zip(o, lc) if v > cut}
            n_small = sum(v <= cut for v in lc)
            shared.append(sum(r["root"] in large for r, v in zip(o, lc) if v <= cut) / max(n_small, 1))
            big_lo.append(2 ** np.sort(lc)[int(round(share * len(lc)))])
        diet_split.append(split2(cc) is not None)
    deaths = [d for d in run["deaths"] if t_lo < d["tick"] <= t_hi]
    kills = [d for d in deaths if d["cause"] == "predation" and "killer_cells" in d]
    ratio = np.array([d["n_cells"] / d["killer_cells"] for d in kills]) if kills else np.array([np.nan])
    opt = c.get("PRED_OPT", 0.35)
    big_cut = np.median(big_lo) if big_lo else np.inf
    out = dict(
        pop=float(np.mean(pop)),
        size_split=float(np.mean(size_split)),
        small_share=float(np.mean(small_share)) if small_share else 0.0,
        size_ratio=float(np.median(size_ratio)) if size_ratio else 1.0,
        shared_root=float(np.mean(shared)) if shared else float("nan"),
        diet_split=float(np.mean(diet_split)),
        c_mean=float(np.mean(c_pop)),
        r_c_size=float(np.mean(r_c_size)),
        kills_per_1k=1000.0 * len(kills) / (t_hi - t_lo),
        pred_share=len(kills) / max(len(deaths), 1),
        prey_ratio=float(np.nanmedian(ratio)),
        near_opt=float(np.mean((ratio > opt / 2) & (ratio < opt * 2))) if kills else 0.0,
        cannibal=float(np.mean((ratio > 0.8) & (ratio < 1.25))) if kills else 0.0,
        by_large=float(np.mean([d["killer_cells"] >= big_cut for d in kills])) if kills else 0.0,
        killer_c_excess=(float(np.mean(carn([d["killer_diet"] for d in kills])) - np.mean(c_pop))
                         if kills else 0.0),
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/trophic")
    ap.add_argument("--late", type=int, default=100000)
    ap.add_argument("--base", default="meat1_step")
    a = ap.parse_args()
    root = Path(a.dir)
    conds = sorted(p.name for p in root.iterdir() if p.is_dir() and load(p))
    rows = {}
    for cnd in conds:
        runs = load(root / cnd)
        rows[cnd] = [seed_stats(runs[s], a.late) for s in sorted(runs)]
    res = dict(late=a.late, conditions={c: summarize(r) for c, r in rows.items()},
               diff_vs_base={c: {k: paired(rows[a.base], rows[c], k) for k in rows[c][0]}
                             for c in conds if c != a.base and len(rows[c]) == len(rows[a.base])},
               per_seed=rows)
    with open(root / "summary.json", "w") as f:
        json.dump(res, f, indent=1)
    keys = list(rows[conds[0]][0])
    print(f"late window ({a.late}, end], mean ± s.e. over seeds (n per condition: "
          + ", ".join(f"{c} {len(rows[c])}" for c in conds) + ")")
    print(f"{'metric':16s}" + "".join(f"{c:>18s}" for c in conds))
    for k in keys:
        print(f"{k:16s}" + "".join(f"{res['conditions'][c][k]['mean']:9.3f}±{res['conditions'][c][k]['se']:6.3f} "
                                   for c in conds))
    print(f"\nsplit counts (seeds with a body-size / diet split in >= 50% of late snapshots):")
    for c in conds:
        print(f"  {c:16s} size {sum(r['size_split'] >= 0.5 for r in rows[c])}/{len(rows[c])}"
              f"   diet {sum(r['diet_split'] >= 0.5 for r in rows[c])}/{len(rows[c])}")


if __name__ == "__main__":
    main()
