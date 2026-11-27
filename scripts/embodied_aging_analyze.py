"""Summarize the damage-aging stress sweep (scripts/embodied_multiseed.py --aging damage).

Usage: uv run python scripts/embodied_aging_analyze.py results/embodied_aging_stress

Expects <root>/s{scale}_{evo|inert}/seed*.json. Per run, over the late window (tick > half the run):
population, abiogenesis inflow, births, death causes, damage at death, lifespan, the age-hazard
slope (log hazard per 1000 ticks of age; > 0 means mortality rises with age), damage-age
correlation among the living, the population mean of the two life-history genes
(sigmoid values; recorded even when inert) and their within-population SD, and linear selection gradients on those genes
(relative lifetime offspring of late deaths regressed on standardized gene values). Condition rows are mean +/- s.e. over seeds;
evo-minus-inert gene differences use Welch's t.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

BIN = 200


def hazard_slope(ages):
    """Slope of log hazard vs age (per 1000 ticks), from age 200 on, bins with >= 30 at risk."""
    ages = np.asarray(ages)
    if len(ages) == 0:
        return math.nan
    xs, ys = [], []
    for lo in range(200, int(ages.max()) + 1, BIN):
        at_risk = (ages >= lo).sum()
        died = ((ages >= lo) & (ages < lo + BIN)).sum()
        if at_risk >= 30 and died > 0:
            xs.append(lo / 1000)
            ys.append(math.log(died / at_risk))
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else math.nan


def selection_gradients(deaths):
    """Linear selection gradients: relative lifetime offspring on standardized (repair, share)."""
    X = np.array([(x["repair"], x["share"], x["n_children"]) for x in deaths], float)
    if len(X) < 10 or X[:, 2].mean() == 0:
        return math.nan, math.nan
    sd = X[:, :2].std(0)
    if (sd == 0).any():
        return math.nan, math.nan
    Z = (X[:, :2] - X[:, :2].mean(0)) / sd
    beta = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], X[:, 2] / X[:, 2].mean(), rcond=None)[0]
    return float(beta[1]), float(beta[2])


def run_metrics(path):
    d = json.load(open(path))
    late_t = d["meta"]["ticks"] // 2
    snaps = [s for s in d["snaps"] if s["tick"] > late_t]
    first, last = snaps[0], snaps[-1]
    deaths = [x for x in d["deaths"] if x["tick"] > late_t]
    ages = [x["age"] for x in deaths]
    living = [o for s in snaps for o in s["orgs"]]
    n_dead = max(len(deaths), 1)
    beta_repair, beta_share = selection_gradients(deaths)
    return dict(
        pop=float(np.mean([len(s["orgs"]) for s in snaps])),
        abio=last["abio"] - first["abio"],
        births=last["births"] - first["births"],
        gen_max=max(o["gen"] for o in last["orgs"]),
        dmg_death_frac=sum(x["cause"] == "damage" for x in deaths) / n_dead,
        high_dmg_death_frac=sum(x["damage"] > 0.5 for x in deaths) / n_dead,
        dmg_at_death=float(np.mean([x["damage"] for x in deaths])) if deaths else math.nan,
        life=float(np.mean(ages)) if ages else math.nan,
        hz_slope=hazard_slope(ages),
        dmg_age_r=float(np.corrcoef([o["age"] for o in living], [o["damage"] for o in living])[0, 1]),
        repair=float(np.mean([o["repair"] for o in last["orgs"]])),
        share=float(np.mean([o["share"] for o in last["orgs"]])),
        repair_sd=float(np.std([o["repair"] for o in last["orgs"]])),
        share_sd=float(np.std([o["share"] for o in last["orgs"]])),
        beta_repair=beta_repair,
        beta_share=beta_share,
    )


def mse(v):
    v = np.asarray([x for x in v if not math.isnan(x)], float)
    if len(v) == 0:
        return math.nan, math.nan, 0
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan, len(v)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return t, df


def main():
    root = Path(sys.argv[1])
    conds = {}
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = [run_metrics(f) for f in sorted(cdir.glob("seed*.json"))]
        if runs:
            conds[cdir.name] = runs
    keys = list(next(iter(conds.values()))[0].keys())
    summary = {}
    for name, runs in conds.items():
        summary[name] = {k: mse([r[k] for r in runs]) for k in keys}
        print(f"\n== {name} (n={len(runs)}) ==")
        for k in keys:
            m, se, n = summary[name][k]
            print(f"  {k:20s} {m:10.3f} +/- {se:.3f}" + ("" if n == len(runs) else f"  (n={n})"))
    print("\n== evo - inert, Welch t on life-history genes ==")
    for name in conds:
        if not name.endswith("_evo"):
            continue
        ctrl = name.replace("_evo", "_inert")
        if ctrl not in conds:
            continue
        for k in ("share", "repair"):
            a = [r[k] for r in conds[name]]
            b = [r[k] for r in conds[ctrl]]
            t, df = welch(a, b)
            print(f"  {name[:-4]:6s} {k:7s} evo {np.mean(a):.3f} vs inert {np.mean(b):.3f}  t={t:+.2f} df={df:.1f}")
    with open(root / "summary.json", "w") as f:
        json.dump(dict(summary=summary, runs=conds), f, indent=1)


if __name__ == "__main__":
    main()
