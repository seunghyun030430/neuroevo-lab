"""Neuroevolution with (separable) CMA-ES.

Every generation draws fresh procedurally generated training worlds; all
population members are evaluated on the same worlds (common random numbers).
Every `val_every` generations the CMA mean is scored on a fixed validation set
and the best one is kept as the run's champion.

usage: python -m pneuro.evolve --arch pyr_hebb --gens 300 --seed 0
"""
import argparse
import json
import os
import time

import cma
import numpy as np

from .models import build_spec, init_params
from .sim import fitness, simulate
from .worlds import P_FLIP, P_PRIOR, make_worlds

VAL_SEED = 777


def evolve(arch, gens=300, pop=64, n_worlds=6, T=500, seed=0, sigma0=0.15,
           val_every=10, n_val=24, out="runs", curriculum=0.6, log=print):
    """curriculum: fraction of generations over which the food mapping anneals from fixed
    (always A, never reversed) to the target distribution (P_PRIOR, P_FLIP). Validation and
    champion selection always use the target distribution."""
    spec = build_spec(arch)
    rng = np.random.default_rng(seed)
    run_dir = os.path.join(out, f"{arch}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)
    x0 = init_params(spec, rng, 0.05)
    es = cma.CMAEvolutionStrategy(x0, sigma0, {
        "popsize": pop, "CMA_diagonal": True, "seed": seed + 1, "verbose": -9,
        "tolfun": 0, "tolx": 0, "tolfunhist": 0, "tolstagnation": 10 ** 9})
    val_worlds = make_worlds(VAL_SEED, n_val, "train")
    best_val, champ = -np.inf, x0.copy()
    hist = []
    t_start = time.time()
    for g in range(gens):
        tg = time.time()
        X = es.ask()
        P = np.asarray(X, np.float32)
        c = min(1.0, g / max(1.0, curriculum * gens)) if curriculum > 0 else 1.0
        worlds = make_worlds(seed * 100_003 + g, n_worlds, "train",
                             p_prior=1.0 - c * (1.0 - P_PRIOR), p_flip=c * P_FLIP)
        st = simulate(P, spec, worlds, T)
        fit = fitness(st, T).mean(1)
        es.tell(X, (-fit).tolist())
        row = dict(gen=g, curriculum=round(c, 3), best=float(fit.max()), mean=float(fit.mean()),
                   sigma=float(es.sigma), sec=time.time() - tg)
        if g % val_every == 0 or g == gens - 1:
            m = np.asarray(es.mean, np.float32)[None]
            vst = simulate(m, spec, val_worlds, T)
            v = float(fitness(vst, T).mean())
            row["val"] = v
            if v > best_val:
                best_val, champ = v, m[0].copy()
                np.savez(os.path.join(run_dir, "champion.npz"), params=champ, arch=arch,
                         val=best_val, gen=g)
            log(f"[{arch} s{seed}] gen {g:4d}  best {row['best']:.3f}  mean {row['mean']:.3f}  "
                f"val {v:.3f} (champ {best_val:.3f})  sigma {es.sigma:.3f}  {row['sec']:.2f}s/gen")
        hist.append(row)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(dict(arch=arch, seed=seed, n_params=spec.n_params, gens=gens, pop=pop,
                       n_worlds=n_worlds, T=T, curriculum=curriculum, best_val=best_val,
                       wall_sec=time.time() - t_start, history=hist), f)
    return champ, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--curriculum", type=float, default=0.6)
    a = ap.parse_args()
    evolve(a.arch, a.gens, a.pop, a.worlds, a.T, a.seed, out=a.out, curriculum=a.curriculum,
           log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
