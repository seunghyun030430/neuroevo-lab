"""Evaluation protocol: champions -> in-distribution + OOD extreme environments.

Metrics per (run, scenario):
  fitness            survival/T + 0.5 * energy gained (same as selection)
  survival_full      fraction of episodes survived to T
  survival_mid       fraction alive at T/2  ("initial" zero-shot survival)
  survival_curve     fraction alive at t = 0, 25, ..., T
  toxic_ratio        toxic eats / all eats
  adapt_curve        toxic ratio as a function of time since the last value-mapping change
  mistake_reduction  1 - (toxic ratio 75+ ticks after a change) / (ratio in the first 50 ticks)
  dmg_*              HP lost to toxins / temperature / starvation
  fit_per_kparam     parameter efficiency

usage: python -m pneuro.evaluate --runs runs --out results
"""
import argparse
import glob
import json
import os

import numpy as np

from .constants import (NSINCE, NW, S_ALIVE, S_DMG_STARVE, S_DMG_TEMP, S_DMG_TOX, S_DIST, S_GAIN,
                        S_NBIN, S_NSINCE, S_NUT, S_TBIN, S_TOX, S_TSINCE)
from .models import build_spec
from .sim import fitness, simulate
from .worlds import SCENARIOS, make_worlds

EVAL_SEED = 31337


def _ratio(t, n):
    tot = t + n
    return float(t / tot) if tot > 0 else float("nan")


def metrics(st, T, n_params):
    fit = fitness(st, T)
    alive = st[:, S_ALIVE]
    tsin = st[:, S_TSINCE:S_TSINCE + NSINCE].sum(0)
    nsin = st[:, S_NSINCE:S_NSINCE + NSINCE].sum(0)
    tbin = st[:, S_TBIN:S_TBIN + NW].sum(0)
    nbin = st[:, S_NBIN:S_NBIN + NW].sum(0)
    early = _ratio(tsin[:2].sum(), nsin[:2].sum())
    late = _ratio(tsin[3:].sum(), nsin[3:].sum())
    return dict(
        fitness=float(fit.mean()), fitness_sd=float(fit.std()),
        survival_full=float((alive >= T).mean()),
        survival_mid=float((alive >= T // 2).mean()),
        survival_steps=float(alive.mean()),
        survival_curve=[float((alive >= t).mean()) for t in range(0, T + 1, 25)],
        energy_gained=float(st[:, S_GAIN].mean()),
        nut=float(st[:, S_NUT].mean()), tox=float(st[:, S_TOX].mean()),
        toxic_ratio=_ratio(st[:, S_TOX].sum(), st[:, S_NUT].sum()),
        adapt_curve=[_ratio(tsin[i], nsin[i]) for i in range(NSINCE)],
        adapt_counts=[float(tsin[i] + nsin[i]) for i in range(NSINCE)],
        episode_curve=[_ratio(tbin[i], nbin[i]) for i in range(NW)],
        mistake_early=early, mistake_late=late,
        mistake_reduction=(1 - late / early) if early and early > 0 and not np.isnan(late) else float("nan"),
        dmg_tox=float(st[:, S_DMG_TOX].mean()), dmg_temp=float(st[:, S_DMG_TEMP].mean()),
        dmg_starve=float(st[:, S_DMG_STARVE].mean()), dist=float(st[:, S_DIST].mean()),
        n_params=n_params, fit_per_kparam=float(fit.mean() / (n_params / 1000)),
    )


def evaluate(runs="runs", out="results", n_worlds=64, T=500, log=print):
    os.makedirs(out, exist_ok=True)
    worlds = {s: make_worlds(EVAL_SEED + i, n_worlds, s) for i, s in enumerate(SCENARIOS)}
    rows = []
    for f in sorted(glob.glob(os.path.join(runs, "*", "champion.npz"))):
        z = np.load(f, allow_pickle=True)
        arch = str(z["arch"])
        seed = int(os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[1])
        spec = build_spec(arch)
        for s in SCENARIOS:
            st = simulate(z["params"][None], spec, worlds[s], T)[0]
            m = metrics(st, T, spec.n_params)
            rows.append(dict(arch=arch, seed=seed, scenario=s, run=os.path.dirname(f), **m))
            log(f"{arch:9s} s{seed} {s:18s} fit {m['fitness']:.3f} surv {m['survival_full']:.2f} "
                f"tox {m['toxic_ratio']:.2f} adapt {m['mistake_reduction']:+.2f}")
    with open(os.path.join(out, "eval.json"), "w") as fh:
        json.dump(dict(T=T, n_worlds=n_worlds, scenarios=SCENARIOS, rows=rows), fh)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--worlds", type=int, default=64)
    a = ap.parse_args()
    evaluate(a.runs, a.out, a.worlds)


if __name__ == "__main__":
    main()
