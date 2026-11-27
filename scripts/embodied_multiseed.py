"""Run the embodied 15-param ecosystem (src/embodied.py) headless for one seed and log
population / lineage / phenotype / behaviour snapshots for convergence analysis.

Usage: uv run python scripts/embodied_multiseed.py --seed 0 --ticks 120000 --out results/embodied_10seed

The world code is not modified. Lineage (founder id), offspring counts and abiogenesis
respawns are tracked by wrapping src.embodied.random_dna / mutate_dna.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import src.embodied as E
from src.dev import mutate_dna as _mutate_dna, random_dna as _random_dna

STATE = {"next_root": 0, "abio": 0, "dna_owner": {}}


def random_dna_tracked(seed=0):
    dna = _random_dna(seed)
    dna.root = STATE["next_root"]
    STATE["next_root"] += 1
    STATE["abio"] += 1
    return dna


def mutate_dna_tracked(dna, seed=0, p_mut=0.35):
    child = _mutate_dna(dna, seed=seed, p_mut=p_mut)
    child.root = dna.root
    parent = STATE["dna_owner"].get(id(dna))
    if parent is not None:
        parent.n_children = getattr(parent, "n_children", 0) + 1
    return child


E.random_dna = random_dna_tracked
E.mutate_dna = mutate_dna_tracked


def dna_vec(dna):
    return np.concatenate([dna.W.ravel(), dna.b.ravel()]).astype(float).tolist()


def body_key(org):
    # canonical shape key from body-frame cell offsets
    pts = sorted((round(float(a) / E.CELL_SCALE), round(float(b) / E.CELL_SCALE)) for a, b in zip(org.rx, org.ry))
    return ";".join(f"{a},{b}" for a, b in pts)


def org_record(org, mv):
    n = len(org.u)
    w = org.W_net
    m = mv.get(org.oid)
    ticks = max(m["t"], 1) if m else 1
    return dict(
        oid=org.oid, root=int(org.dna.root), gen=org.gen, age=org.age, energy=round(org.energy, 4),
        hp=round(org.hp, 4), eaten=org.eaten, n_children=getattr(org, "n_children", 0),
        n_cells=n, n_boundary=int(org.is_boundary.sum()), radius=round(org.radius, 4),
        n_edges=int((w != 0).sum()), w_pos=float(w[w > 0].sum()), w_neg=float(w[w < 0].sum()),
        mean_act=float(org.act.mean()) if n else 0.0,
        speed=(m["dist"] / ticks) if m else 0.0, turn=(m["turn"] / ticks) if m else 0.0,
        dna=dna_vec(org.dna), sigma=float(org.dna.sigma), body=body_key(org),
        # Gene values (sigmoid of lh), recorded even when the world pins them (lh_inert)
        damage=round(float(org.damage), 4), repair=E.repair_rate(org.dna) / E.REPAIR_MAX,
        share=E.damage_share(org.dna),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=120000)
    ap.add_argument("--snap", type=int, default=1000)
    ap.add_argument("--out", default="results/embodied_10seed")
    ap.add_argument("--aging", default="cutoff", choices=E.AGING_MODES)
    ap.add_argument("--dmg-scale", type=float, default=1.0, help="damage-mode stress: multiplies damage input")
    ap.add_argument("--lh-inert", action="store_true", help="damage mode: pin repair/share, genes drift only")
    ap.add_argument("--lh-shuffle", type=int, default=0,
                    help="damage mode: permute life-history genes among the living every N ticks")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a numeric src.embodied constant for this run (repeatable)")
    a = ap.parse_args()
    for kv in a.set:
        name, val = kv.split("=", 1)
        if not hasattr(E, name):
            raise SystemExit(f"unknown constant {name}")
        setattr(E, name, type(getattr(E, name))(val))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = E.EmbodiedWorld(seed=a.seed, aging=a.aging, dmg_scale=a.dmg_scale, lh_inert=a.lh_inert,
                         lh_shuffle=a.lh_shuffle)
    STATE["abio"] = 0  # initial founders are not respawns
    n_init = len(w.orgs)

    mv = {}  # oid -> movement accumulators
    prev = {o.oid: (o.x, o.y, o.hd, o) for o in w.orgs}
    deaths, snaps = [], []
    t0 = time.time()
    for t in range(1, a.ticks + 1):
        STATE["dna_owner"] = {id(o.dna): o for o in w.orgs}
        w.step()
        cur = {}
        for o in w.orgs:
            cur[o.oid] = (o.x, o.y, o.hd, o)
            p = prev.get(o.oid)
            if p is not None:
                m = mv.setdefault(o.oid, {"dist": 0.0, "turn": 0.0, "t": 0})
                m["dist"] += math.hypot(o.x - p[0], o.y - p[1])
                dh = (o.hd - p[2] + math.pi) % (2 * math.pi) - math.pi
                m["turn"] += abs(dh)
                m["t"] += 1
        for oid in prev.keys() - cur.keys():
            o = prev[oid][3]
            rec = org_record(o, mv)
            rec["tick"] = t
            if o.hp <= 0.0:
                rec["cause"] = "starvation"
            elif a.aging == "cutoff" and o.age >= E.MAX_AGE:
                rec["cause"] = "old_age"
            else:
                rec["cause"] = "damage"  # damage-mode hazard draw
            rec.pop("body"); rec.pop("dna")
            deaths.append(rec)
            mv.pop(oid, None)
        prev = cur
        if t % a.snap == 0:
            snaps.append(dict(tick=t, births=w.total_births, deaths=w.total_deaths, abio=STATE["abio"],
                              food_alive=int(w.falive.sum()), orgs=[org_record(o, mv) for o in w.orgs]))
            if t % (a.snap * 20) == 0:
                gens = [o.gen for o in w.orgs]
                print(f"seed {a.seed} t={t} pop={len(w.orgs)} gen_max={max(gens)} births={w.total_births} "
                      f"abio={STATE['abio']} {time.time() - t0:.0f}s", flush=True)

    meta = dict(seed=a.seed, aging=a.aging, dmg_scale=a.dmg_scale, lh_inert=a.lh_inert, lh_shuffle=a.lh_shuffle, ticks=a.ticks, snap=a.snap, n_init=n_init, wall_s=time.time() - t0,
                constants={k: getattr(E, k) for k in ["WORLD_SIZE", "N_FOOD", "FOOD_REGROW", "N_MAX", "N_MIN", "MIN_AGE",
                                                       "MAX_AGE", "REPRO_TH", "REPRO_COST", "REPRO_CD", "DMG_BASE",
                                                       "DMG_ACT", "REPAIR_MAX", "REPAIR_COST", "DMG_COST",
                                                       "DMG_THRUST", "DMG_HAZARD", "DMG_HAZARD_EXP"]})
    with open(out / f"seed{a.seed}.json", "w") as f:
        json.dump(dict(meta=meta, snaps=snaps, deaths=deaths), f)
    print(f"seed {a.seed} done {meta['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
