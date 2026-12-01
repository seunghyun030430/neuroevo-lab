"""Compare ecology conditions (habitat split, contact, predation, organism sensing) written by
scripts/embodied_multiseed.py under <dir>/<condition>/seed*.json(.xz).

Per seed, over the late window (--late, end]: population, death causes, kill rate, body size
and its spread, body-shape and founder-lineage diversity, genome spread, body extent, and the
size of predation victims and of organisms that killed. Under a habitat split it also compares
the left (uniform food) and right (patchy food) halves: body size, shape overlap and genome
distance between the halves relative to the spread within them.

Usage: uv run python scripts/ecology_analyze.py --dir results/ecology [--late 40000] [--base base]
Writes <dir>/summary.json and prints mean +- s.e. over seeds, with paired diffs vs --base.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cell_cap_analyze import eff_number  # noqa: E402
from sense_ablation_analyze import load, paired, summarize  # noqa: E402

WORLD_HALF = 96.0


def extent(key):
    pts = np.array([[int(v) for v in p.split(",")] for p in key.split(";")])
    return np.ptp(pts[:, 0]) + 1, np.ptp(pts[:, 1]) + 1


def spread(dna):
    dna = np.asarray(dna, float)
    return float(np.linalg.norm(dna - dna.mean(0), axis=1).mean()) if len(dna) > 1 else float("nan")


def seed_stats(run, t_lo):
    t_hi = run["meta"]["ticks"]
    snaps = {s["tick"]: s for s in run["snaps"]}
    ticks = sorted(t for t in snaps if t_lo < t <= t_hi)
    late = [snaps[t] for t in ticks]
    orgs = [o for s in late for o in s["orgs"]]
    deaths = [d for d in run["deaths"] if t_lo < d["tick"] <= t_hi]
    cause = Counter(d["cause"] for d in deaths)
    nd = max(len(deaths), 1)
    victims = [d["n_cells"] for d in deaths if d["cause"] == "predation"]
    killers = [d["n_cells"] for d in deaths if d.get("n_kills", 0) > 0]
    ext = [extent(o["body"]) for o in orgs]
    last = late[-1]["orgs"]
    out = dict(
        pop=float(np.mean([len(s["orgs"]) for s in late])),
        starve_share=cause["starvation"] / nd,
        pred_share=cause["predation"] / nd,
        kills_per_1k=(snaps[t_hi].get("kills", 0) - snaps[t_lo].get("kills", 0)) / (t_hi - t_lo) * 1000.0,
        killer_share=float(np.mean([d.get("n_kills", 0) > 0 for d in deaths])) if deaths else 0.0,
        death_age=float(np.mean([d["age"] for d in deaths])) if deaths else float("nan"),
        cells=float(np.mean([o["n_cells"] for o in orgs])),
        cells_sd=float(np.mean([np.std([o["n_cells"] for o in s["orgs"]]) for s in late])),
        victim_cells=float(np.mean(victims)) if victims else float("nan"),
        killer_cells=float(np.mean(killers)) if killers else float("nan"),
        shapes_eff=float(np.mean([eff_number([o["body"] for o in s["orgs"]]) for s in late])),
        n_roots=float(np.mean([len({o["root"] for o in s["orgs"]}) for s in late])),
        dna_spread=float(np.mean([spread([o["dna"] for o in s["orgs"]]) for s in late])),
        aspect=float(np.mean([l / w for w, l in ext])),
        speed=float(np.mean([o["speed"] for o in orgs if o["age"] >= 400])),
        gen_max=max(o["gen"] for o in last),
    )
    if run["meta"]["constants"].get("FOOD_SPLIT"):
        left = [o for o in orgs if o["x"] < WORLD_HALF]
        right = [o for o in orgs if o["x"] >= WORLD_HALF]
        kl, kr = Counter(o["body"] for o in left), Counter(o["body"] for o in right)
        dl = np.array([o["dna"] for o in left], float)
        dr = np.array([o["dna"] for o in right], float)
        within = 0.5 * (spread(dl) + spread(dr))
        out.update(
            left_share=len(left) / len(orgs),
            cells_left=float(np.mean([o["n_cells"] for o in left])),
            cells_right=float(np.mean([o["n_cells"] for o in right])),
            # share of the left half's organisms whose exact body also occurs in the right half
            shape_overlap=sum(c for b, c in kl.items() if b in kr) / max(len(left), 1),
            half_dna_gap=float(np.linalg.norm(dl.mean(0) - dr.mean(0)) / within),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/ecology")
    ap.add_argument("--late", type=int, default=40000)
    ap.add_argument("--base", default="base")
    a = ap.parse_args()
    root = Path(a.dir)
    conds = sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda c: (c != a.base, c))
    rows = {}
    for c in conds:
        runs = load(root / c)
        rows[c] = {s: seed_stats(r, a.late) for s, r in runs.items()}
    seeds = sorted(set.intersection(*(set(r) for r in rows.values())))
    res = dict(window=[a.late, None], seeds=seeds, conditions={}, diff_vs_base={})
    common = list(rows[a.base][seeds[0]])
    for c in conds:
        rr = [rows[c][s] for s in seeds]
        res["conditions"][c] = summarize(rr)
        if c != a.base:
            bb = [rows[a.base][s] for s in seeds]
            res["diff_vs_base"][c] = {k: paired(bb, rr, k) for k in common
                                      if np.isfinite([x[k] for x in bb + rr]).all()}
    with open(root / "summary.json", "w") as f:
        json.dump(res, f, indent=1)

    keys = list(dict.fromkeys(k for c in conds for k in res["conditions"][c]))
    print(f"window ticks > {a.late}, seeds {seeds}")
    print(f"{'metric':14s}" + "".join(f"{c:>18s}" for c in conds))
    for k in keys:
        cells = ""
        for c in conds:
            s = res["conditions"][c].get(k)
            cells += f"{s['mean']:11.3f}±{s['se']:6.3f}" if s and np.isfinite(s["mean"]) else f"{'-':>18s}"
        print(f"{k:14s}{cells}")
    print(f"\npaired diff vs {a.base} (mean ± s.e., n negative of n)")
    for k in common:
        line = ""
        for c in conds[1:]:
            d = res["diff_vs_base"][c].get(k)
            line += f"{d['mean']:+10.3f}±{d['se']:6.3f}({d['n_negative']:2d}-)" if d else f"{'-':>24s}"
        print(f"{k:14s}{line}")


if __name__ == "__main__":
    main()
