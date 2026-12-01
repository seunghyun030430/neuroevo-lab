"""Isolated taxis assay: can an evolved body + nerve net steer toward a food item it senses?

Each trial places one organism, at rest, with a single food item FOOD_DIST ahead of it at a
relative bearing (0 = straight ahead, positive = counter-clockwise, i.e. to its left), and
runs TICKS ticks with food sensing on (SENSE_GAIN 1) or off (0). Same genome, same start, so
the on - off difference is what the food signal buys. Organisms are spaced so that none can
sense or reach another trial's food within TICKS.

Genomes: adults from the last snapshot of each seed's normal run in --runs dirs, plus random
genomes as an unevolved baseline.

Usage: uv run python scripts/taxis_assay.py --runs results/sense_ablation_x results/sense_ablation_patch8_x
Writes results/taxis_assay/summary.json and prints mean +- s.e. over seeds.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.embodied as E  # noqa: E402
from src.genome import Genome, random_genome  # noqa: E402
from runio import read_run, run_paths  # noqa: E402

BEARINGS_DEG = (0, 60, -60, 120, -120, 180)
FOOD_DIST = 5.0
TICKS = 50
SPACING = 32.0
TURN_TICKS = 15          # early window for the signed turn toward the food side


def genome_from_record(rec):
    v = np.asarray(rec["dna"], np.float32)
    return Genome(W=v[:12].reshape(3, 4).copy(), b=v[12:15].copy(), sigma=float(rec["sigma"]),
                  diet=float(rec.get("diet", 0.0)))


def run_batch(genomes, bearing, gain):
    """One world, one organism + one food item per slot. Returns per-genome trial records."""
    E.SENSE_GAIN = gain
    w = E.EmbodiedWorld(seed=0, n_init=0)
    w.falive[:] = False
    w.ftimer[:] = 10 ** 9            # no regrowth during the assay
    side = int((E.WORLD_SIZE - SPACING) // SPACING)
    assert len(genomes) <= side * side and len(genomes) <= len(w.fx)
    orgs, food_xy = [], []
    for k, g in enumerate(genomes):
        x = SPACING * (1 + k % side)
        y = SPACING * (1 + k // side)
        hd = 0.0
        org = E.build_organism(k, g, x, y, hd, energy=0.5)   # energy 0.5: hunger cue is 0
        org.age = E.MIN_AGE  # adult; energy stays below REPRO_TH so nobody reproduces
        a = hd + math.radians(bearing)
        fx, fy = x + FOOD_DIST * math.cos(a), y + FOOD_DIST * math.sin(a)
        w.fx[k], w.fy[k], w.falive[k] = fx, fy, True
        orgs.append(org)
        food_xy.append((fx, fy))
    w.orgs = list(orgs)
    w.next_oid = len(orgs)
    t_eat = [None] * len(orgs)
    d_min = [FOOD_DIST] * len(orgs)
    hd_early = [0.0] * len(orgs)
    turned = [0.0] * len(orgs)        # signed, unwrapped heading change (+ = counter-clockwise)
    prev_hd = [o.hd for o in orgs]
    for t in range(1, TICKS + 1):
        w.step()
        for k, o in enumerate(orgs):
            turned[k] += (o.hd - prev_hd[k] + math.pi) % (2.0 * math.pi) - math.pi
            prev_hd[k] = o.hd
            if t_eat[k] is None:
                d = math.hypot(o.x - food_xy[k][0], o.y - food_xy[k][1])
                d_min[k] = min(d_min[k], d)
                if o.eaten > 0:
                    t_eat[k] = t
            if t == TURN_TICKS:
                hd_early[k] = turned[k]
    return [dict(ate=t_eat[k] is not None, t_eat=t_eat[k] if t_eat[k] is not None else TICKS + 1,
                 approach=FOOD_DIST - d_min[k], turn=hd_early[k]) for k in range(len(orgs))]


def assay(genomes, gain_on=1.0):
    """Per bearing and gain: list of trial records over genomes."""
    per_slot = int((E.WORLD_SIZE - SPACING) // SPACING) ** 2
    out = {}
    for b in BEARINGS_DEG:
        for gain in (gain_on, 0.0):
            recs = []
            for i in range(0, len(genomes), per_slot):
                recs += run_batch(genomes[i:i + per_slot], b, gain)
            out[(b, "on" if gain == gain_on else "off")] = recs
    E.SENSE_GAIN = 1.0
    return out


def seed_metrics(res):
    """Collapse one seed's trials into on/off means per bearing and overall."""
    m = {}
    for b in BEARINGS_DEG:
        for tag in ("on", "off"):
            r = res[(b, tag)]
            m[f"eat_{tag}_{b}"] = float(np.mean([x["ate"] for x in r]))
            m[f"approach_{tag}_{b}"] = float(np.mean([x["approach"] for x in r]))
            if b in (60, -60, 120, -120):
                # signed heading change toward the food side (positive = turned toward food)
                m[f"turn_{tag}_{b}"] = float(np.mean([x["turn"] for x in r])) * (1 if b > 0 else -1)
    for tag in ("on", "off"):
        m[f"eat_{tag}"] = float(np.mean([m[f"eat_{tag}_{b}"] for b in BEARINGS_DEG]))
        m[f"approach_{tag}"] = float(np.mean([m[f"approach_{tag}_{b}"] for b in BEARINGS_DEG]))
        m[f"turn_{tag}"] = float(np.mean([m[f"turn_{tag}_{b}"] for b in (60, -60, 120, -120)]))
    return m


def mean_se(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), n=len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/sense_ablation_x", "results/sense_ablation_patch8_x"])
    ap.add_argument("--per-seed", type=int, default=30)
    ap.add_argument("--out", default="results/taxis_assay")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="SENSE_GAIN of the 'on' arm; -1 inverts the food signal (oracle check)")
    a = ap.parse_args()
    E.N_MIN = 0  # no abiogenesis in the assay worlds
    rng = np.random.default_rng(0)

    groups = {}
    for d in a.runs:
        per_seed = []
        for p in run_paths(Path(d, "normal")).values():
            snap = read_run(p)["snaps"][-1]
            adults = [o for o in snap["orgs"] if o["age"] >= E.MIN_AGE]
            pick = rng.choice(len(adults), size=min(a.per_seed, len(adults)), replace=False)
            per_seed.append([genome_from_record(adults[i]) for i in pick])
        groups[Path(d).name] = per_seed
    groups["random"] = [[random_genome(seed=10_000 + 100 * s + i) for i in range(a.per_seed)] for s in range(10)]

    summary = {}
    for name, per_seed in groups.items():
        rows = [seed_metrics(assay(gs, a.gain)) for gs in per_seed]
        keys = rows[0].keys()
        block = {k: mean_se([r[k] for r in rows]) for k in keys}
        for metric in ("eat", "approach", "turn"):
            block[f"{metric}_diff"] = mean_se([r[f"{metric}_on"] - r[f"{metric}_off"] for r in rows])
        for b in BEARINGS_DEG:
            block[f"eat_diff_{b}"] = mean_se([r[f"eat_on_{b}"] - r[f"eat_off_{b}"] for r in rows])
        summary[name] = block

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as f:
        json.dump(dict(gain_on=a.gain, bearings=BEARINGS_DEG, food_dist=FOOD_DIST, ticks=TICKS, summary=summary), f, indent=1)

    f = lambda s: f"{s['mean']:+.3f} ± {s['se']:.3f}"  # noqa: E731
    for name, blk in summary.items():
        print(f"\n== {name} (n={blk['eat_on']['n']} seeds) ==")
        print(f"  P(eat within {TICKS} ticks): on {blk['eat_on']['mean']:.3f}  off {blk['eat_off']['mean']:.3f}  diff {f(blk['eat_diff'])}")
        print(f"  approach (units):          on {blk['approach_on']['mean']:.3f}  off {blk['approach_off']['mean']:.3f}  diff {f(blk['approach_diff'])}")
        print(f"  signed turn toward food:   on {blk['turn_on']['mean']:+.3f}  off {blk['turn_off']['mean']:+.3f}  diff {f(blk['turn_diff'])}")
        print("  eat diff by bearing:", "  ".join(f"{b}°:{f(blk[f'eat_diff_{b}'])}" for b in BEARINGS_DEG))


if __name__ == "__main__":
    main()
