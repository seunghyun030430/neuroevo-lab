"""Run the embodied 15-param ecosystem (src/embodied.py) headless for one seed and log
population / lineage / phenotype / behaviour snapshots for convergence analysis.

Usage: uv run python scripts/embodied_multiseed.py --seed 0 --ticks 120000 --out results/embodied_10seed

Lineage (founder id) and abiogenesis respawns are tracked by wrapping src.embodied.random_genome /
mutate_genome. Offspring counts, path length (speed) and turning come from the world itself.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.embodied as E  # noqa: E402
import src.features as F  # noqa: E402
from src.genome import mutate_genome as _mutate_genome, random_genome as _random_genome  # noqa: E402
from runio import write_run  # noqa: E402

STATE = {"next_root": 0, "abio": 0}


def random_genome_tracked(seed=0):
    genome = _random_genome(seed)
    genome.root = STATE["next_root"]
    STATE["next_root"] += 1
    STATE["abio"] += 1
    return genome


def mutate_genome_tracked(genome, seed=0, p_mut=0.35):
    child = _mutate_genome(genome, seed=seed, p_mut=p_mut)
    child.root = genome.root
    return child


E.random_genome = random_genome_tracked
E.mutate_genome = mutate_genome_tracked


def genome_vec(genome):
    return np.concatenate([genome.W.ravel(), genome.b.ravel()]).astype(float).tolist()


def body_key(org):
    # canonical shape key from body-frame cell offsets
    pts = sorted((round(float(a) / E.CELL_SCALE), round(float(b) / E.CELL_SCALE)) for a, b in zip(org.rx, org.ry))
    return ";".join(f"{a},{b}" for a, b in pts)


def org_record(org):
    n = len(org.u)
    w = org.W_net
    ticks = max(org.age, 1)
    return dict(
        oid=org.oid, root=int(org.genome.root), gen=org.gen, age=org.age, energy=round(org.energy, 4),
        x=round(org.x, 2), y=round(org.y, 2), n_kills=org.n_kills, hormone=round(org.hormone, 4),
        hp=round(org.hp, 4), eaten=org.eaten, n_children=org.n_children,
        n_cells=n, n_boundary=int(org.is_boundary.sum()), radius=round(org.radius, 4),
        n_edges=int((w != 0).sum()), w_pos=float(w[w > 0].sum()), w_neg=float(w[w < 0].sum()),
        mean_act=float(org.act.mean()) if n else 0.0,
        speed=org.odo / ticks, turn=org.turn / ticks,
        # JSON key stays "dna" so earlier result files keep the same schema
        dna=genome_vec(org.genome), sigma=float(org.genome.sigma), diet=round(float(org.genome.diet), 4),
        body=body_key(org),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=120000)
    ap.add_argument("--snap", type=int, default=1000)
    ap.add_argument("--out", default="results/embodied_10seed")
    ap.add_argument("--feature", action="append", default=[], metavar="FEATURE=VARIANT",
                    help="choose a feature variant (repeatable), e.g. hormone=meal; see --list-features")
    ap.add_argument("--list-features", action="store_true", help="print the features and their variants")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a numeric src.embodied constant for this run (repeatable)")
    ap.add_argument("--sense-off-at", type=int, default=0, metavar="TICK",
                    help="set SENSE_GAIN=0 from this tick on (acute food-sensing ablation); 0 = never")
    ap.add_argument("--switch-at", nargs=2, action="append", default=[], metavar=("TICK", "NAME=VALUE"),
                    help="set a numeric src.embodied constant from this tick on (repeatable), e.g. an acute knockout")
    a = ap.parse_args()
    if a.list_features:
        print(F.describe())
        return
    try:
        chosen = F.parse(a.feature)
        F.apply(chosen)                 # features first, raw --set overrides after
    except ValueError as e:
        raise SystemExit(str(e))
    features = {n: chosen.get(n, f["default"]) for n, f in F.FEATURES.items()}
    switches = {}
    for tick, kv in a.switch_at:
        name, val = kv.split("=", 1)
        if not hasattr(E, name):
            raise SystemExit(f"unknown constant {name}")
        switches.setdefault(int(tick), []).append((name, type(getattr(E, name))(val)))
    for kv in a.set:
        name, val = kv.split("=", 1)
        if not hasattr(E, name):
            raise SystemExit(f"unknown constant {name}")
        setattr(E, name, type(getattr(E, name))(val))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = E.EmbodiedWorld(seed=a.seed)
    STATE["abio"] = 0  # initial founders are not respawns
    n_init = len(w.orgs)

    deaths, snaps = [], []
    dead_eaten = 0  # food eaten by organisms that have died, for the world-wide intake count
    t0 = time.time()
    for t in range(1, a.ticks + 1):
        if a.sense_off_at and t == a.sense_off_at:
            E.SENSE_GAIN = 0.0
        for name, val in switches.get(t, ()):
            setattr(E, name, val)
        w.step()
        for o in w.last_deaths:
            dead_eaten += o.eaten
            rec = org_record(o)
            rec["tick"] = t
            rec["cause"] = o.cause
            if o.cause == "predation":    # who ate it: size-ratio and diet of the kill
                rec["killer_cells"] = len(o.killer.u)
                rec["killer_diet"] = round(float(o.killer.genome.diet), 4)
                o.killer = None
            rec.pop("body"); rec.pop("dna")
            deaths.append(rec)
        if t % a.snap == 0:
            snaps.append(dict(tick=t, births=w.total_births, deaths=w.total_deaths, kills=w.total_kills, abio=STATE["abio"],
                              food_alive=int(w.falive.sum()),
                              eaten_total=dead_eaten + sum(o.eaten for o in w.orgs), orgs=[org_record(o) for o in w.orgs]))
            if t % (a.snap * 20) == 0:
                gens = [o.gen for o in w.orgs]
                print(f"seed {a.seed} t={t} pop={len(w.orgs)} gen_max={max(gens)} births={w.total_births} "
                      f"abio={STATE['abio']} {time.time() - t0:.0f}s", flush=True)

    meta = dict(seed=a.seed, ticks=a.ticks, snap=a.snap, sense_off_at=a.sense_off_at, switch_at=a.switch_at,
                n_init=n_init, wall_s=time.time() - t0, features=features,
                overrides=a.set,
                constants={k: getattr(E, k) for k in ["BODY_MAX_CELLS", "BODY_STEPS", "WORLD_SIZE", "N_FOOD", "FOOD_REGROW", "N_MAX", "N_MIN",
                                                       "MIN_AGE", "MAX_AGE", "REPRO_TH", "REPRO_COST", "REPRO_CD",
                                                       "SENSE_GAIN", "SENSE_CROSS", "FOOD_PATCHES", "FOOD_PATCH_SD", "FOOD_PATCH_LIFE",
                                                       "FOOD_SPLIT", "SENSE_ORG_GAIN", "CONTACT", "PREDATION", "PRED_RATIO",
                                                       "PRED_GAIN_PER_CELL", "PRED_OPT", "PRED_WIDTH", "PRED_HANDLE", "DIET_Q",
                                                       "HORMONE_GAIN", "HORMONE_DECAY",
                                                       "HORMONE_FIX", "HORMONE_SRC", "HORMONE_STATE_FIX"]})
    write_run(out / f"seed{a.seed}.json.xz", dict(meta=meta, snaps=snaps, deaths=deaths))
    print(f"seed {a.seed} done {meta['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
