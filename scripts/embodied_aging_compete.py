"""Head-to-head competition assays for the damage-aging life-history genes.

Usage: uv run python scripts/embodied_aging_compete.py --out results/embodied_aging_compete

Per (stress, seed): one burn-in in damage mode with frozen life-history genes, then each contrast
continues a copy of that world. At assay start every living organism is randomly assigned type A
(contrast genes) or type B (reference genes: repair and share at their midpoints); life-history
genes then copy to children unmutated while bodies keep evolving. Type frequencies, damage, age
and births are recorded every --every ticks. The selection coefficient is the slope of
logit(freq A) per 1000 ticks; the "neutral" contrast differs by 1e-3 in raw share gene only and
measures drift. Analysis: scripts/embodied_aging_compete_analyze.py.
"""
import argparse
import copy
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import embodied as E  # noqa: E402

REF = (0.0, 0.0)
CONTRASTS = {
    "neutral": (0.0, 1e-3),
    "share_low": (0.0, -2.2),
    "share_high": (0.0, 2.2),
    "repair_low": (-2.2, 0.0),
    "repair_high": (2.2, 0.0),
}


def burn_in(job):
    scale, seed, ticks = job
    w = E.EmbodiedWorld(seed=seed, aging="damage", dmg_scale=scale, lh_frozen=True)
    for _ in range(ticks):
        w.step()
    return (scale, seed), pickle.dumps(w)


def type_of(org, a):
    lh = org.dna.lh
    if lh[0] == np.float32(a[0]) and lh[1] == np.float32(a[1]):
        return "A"
    if lh[0] == np.float32(REF[0]) and lh[1] == np.float32(REF[1]):
        return "B"
    return "other"


def snapshot(w, a):
    out = {"tick": w.tick}
    for t in ("A", "B", "other"):
        g = [o for o in w.orgs if type_of(o, a) == t]
        out[t] = dict(
            n=len(g),
            damage=float(np.mean([o.damage for o in g])) if g else None,
            age=float(np.mean([o.age for o in g])) if g else None,
        )
    return out


def assay(job):
    (scale, seed), blob, name, ticks, every = job
    a = CONTRASTS[name]
    w = pickle.loads(blob)
    rng = np.random.default_rng([seed, int(scale * 100), list(CONTRASTS).index(name)])
    for org in w.orgs:
        org.dna = copy.copy(org.dna)
        org.dna.lh = np.array(a if rng.random() < 0.5 else REF, np.float32)
    births = {"A": 0, "B": 0, "other": 0}
    snaps = [snapshot(w, a)]
    for _ in range(ticks):
        before = {o.oid for o in w.orgs}
        w.step()
        for o in w.orgs:
            if o.oid not in before:
                births[type_of(o, a)] += 1
        if w.tick % every == 0:
            snaps.append(snapshot(w, a))
    return dict(scale=scale, seed=seed, contrast=name, lh_a=a, lh_ref=REF, births=births,
                snaps=snaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--burn", type=int, default=15000)
    ap.add_argument("--ticks", type=int, default=20000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--contrasts", nargs="+", default=list(CONTRASTS))
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, k, args.burn) for s in args.scales for k in range(args.seeds)]
    with Pool(args.workers) as pool:
        worlds = dict(pool.map(burn_in, jobs))
        print(f"burn-in done: {len(worlds)} worlds", flush=True)
        ajobs = [(key, blob, c, args.ticks, args.every)
                 for key, blob in worlds.items() for c in args.contrasts]
        for r in pool.imap_unordered(assay, ajobs):
            d = out / f"s{r['scale']}" / r["contrast"]
            d.mkdir(parents=True, exist_ok=True)
            r["meta"] = dict(burn=args.burn, ticks=args.ticks, every=args.every)
            json.dump(r, open(d / f"seed{r['seed']}.json", "w"))
            last = r["snaps"][-1]
            print(f"s{r['scale']} {r['contrast']:12s} seed{r['seed']} "
                  f"A={last['A']['n']} B={last['B']['n']} other={last['other']['n']}", flush=True)


if __name__ == "__main__":
    main()
