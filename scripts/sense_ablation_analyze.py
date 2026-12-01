"""Compare food-sensing ablation runs written by scripts/embodied_multiseed.py.

Expects <dir>/{normal,acute,chronic}/seed*.json(.xz):
  normal  - SENSE_GAIN 1 throughout
  acute   - same as normal, food sensing cut at --sense-off-at (evolved genomes lose the signal)
  chronic - SENSE_GAIN 0 from tick 0 (populations evolve without the signal)

Usage: uv run python scripts/sense_ablation_analyze.py --dir results/sense_ablation [--late 30000]
Patchy-food runs use the same layout under another --dir (e.g. results/sense_ablation_patch8).
Writes <dir>/summary.json and prints mean +- s.e. over seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from runio import read_run, run_paths


def load(d):
    return {s: read_run(p) for s, p in run_paths(d).items()}


def window_stats(run, t_lo, t_hi):
    """Per-seed metrics over ticks (t_lo, t_hi]: mean population, food intake per 1000
    organism-ticks, births per 1000 ticks, starvation share of deaths, abiogenesis respawns,
    mean speed and turning of adults, top generation, standing food, mean age at death,
    mean cell count."""
    snaps = {s["tick"]: s for s in run["snaps"]}
    ticks = sorted(t for t in snaps if t_lo < t <= t_hi)
    pop = np.array([len(snaps[t]["orgs"]) for t in ticks], float)
    a, b = snaps[t_lo], snaps[t_hi]
    org_ticks = pop.mean() * (t_hi - t_lo)
    deaths = [d for d in run["deaths"] if t_lo < d["tick"] <= t_hi]
    starved = sum(d["cause"] == "starvation" for d in deaths)
    orgs = [o for t in ticks for o in snaps[t]["orgs"] if o["age"] >= 200]
    return dict(
        pop=float(pop.mean()),
        intake=(b["eaten_total"] - a["eaten_total"]) / org_ticks * 1000.0,
        births=(b["births"] - a["births"]) / (t_hi - t_lo) * 1000.0,
        starve_share=starved / max(len(deaths), 1),
        abio=b["abio"] - a["abio"],
        speed=float(np.mean([o["speed"] for o in orgs])),
        turn=float(np.mean([o["turn"] for o in orgs])),
        gen_max=max(o["gen"] for o in snaps[t_hi]["orgs"]),
        food_alive=float(np.mean([snaps[t]["food_alive"] for t in ticks])),
        death_age=float(np.mean([d["age"] for d in deaths])) if deaths else float("nan"),
        cells=float(np.mean([o["n_cells"] for t in ticks for o in snaps[t]["orgs"]])),
    )


def summarize(rows):
    keys = rows[0].keys()
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), n=len(v))
    return out


def paired(a_rows, b_rows, key):
    d = np.array([b[key] - a[key] for a, b in zip(a_rows, b_rows)], float)
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), n=len(d),
                n_negative=int((d < 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/sense_ablation")
    ap.add_argument("--late", type=int, default=30000, help="start of the late window for chronic vs normal")
    a = ap.parse_args()
    root = Path(a.dir)
    runs = {c: load(root / c) for c in ("normal", "acute", "chronic")}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    t_end = runs["normal"][seeds[0]]["meta"]["ticks"]
    t_cut = runs["acute"][seeds[0]]["meta"]["sense_off_at"] - 1

    res = dict(seeds=seeds)
    # Chronic: evolved with vs without the food signal, late window before the acute cut
    late = {c: [window_stats(runs[c][s], a.late, t_cut) for s in seeds] for c in ("normal", "chronic")}
    res["chronic_window"] = [a.late, t_cut]
    res["chronic"] = {c: summarize(late[c]) for c in late}
    res["chronic_diff"] = {k: paired(late["normal"], late["chronic"], k) for k in late["normal"][0]}
    # Acute: same evolved populations, signal kept vs cut, window after the cut
    post = {c: [window_stats(runs[c][s], t_cut, t_end) for s in seeds] for c in ("normal", "acute")}
    res["acute_window"] = [t_cut, t_end]
    res["acute"] = {c: summarize(post[c]) for c in post}
    res["acute_diff"] = {k: paired(post["normal"], post["acute"], k) for k in post["normal"][0]}

    with open(root / "summary.json", "w") as f:
        json.dump(res, f, indent=1)

    def show(title, block, diff):
        print(f"\n== {title} ==")
        conds = list(block)
        print(f"{'metric':14s}" + "".join(f"{c:>20s}" for c in conds) + f"{'paired diff':>22s}")
        for k in block[conds[0]]:
            cells = "".join(f"{block[c][k]['mean']:12.3f} ± {block[c][k]['se']:5.3f}" for c in conds)
            dd = diff[k]
            print(f"{k:14s}{cells}{dd['mean']:+12.3f} ± {dd['se']:5.3f} ({dd['n_negative']}/{dd['n']} neg)")

    print(f"seeds: {seeds}")
    show(f"chronic: evolved without food sensing, ticks {a.late}-{t_cut}", res["chronic"], res["chronic_diff"])
    show(f"acute: food sensing cut at {t_cut}, ticks {t_cut}-{t_end}", res["acute"], res["acute_diff"])


if __name__ == "__main__":
    main()
