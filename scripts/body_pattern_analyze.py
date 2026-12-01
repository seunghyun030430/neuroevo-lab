"""Body-plan and behaviour patterns of long runs written by scripts/embodied_multiseed.py.

Per seed, over the late window (--late, end]: body size and its trajectory, body extent in the
body grid (width across the midline, length front to back, share of bodies spanning the whole
grid width), boundary-cell share, speed and turning of adults, nerve-net activity and
excitation balance, mutation step size, body-shape and founder-lineage counts at the last
snapshot, starvation share and age at death, and rank correlations among organisms that died in
the window (cells vs intake rate, speed vs intake rate). A random-genome baseline of the same
body metrics comes first.

Usage: uv run python scripts/body_pattern_analyze.py --dir results/evo_free/uniform [--late 90000]
Writes <dir>/patterns.json and prints mean +- s.e. over seeds.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.embodied as E  # noqa: E402
from src.genome import random_genome  # noqa: E402
from runio import read_run, run_paths  # noqa: E402


def extent(pts):
    pts = np.asarray(pts)
    return int(np.ptp(pts[:, 0]) + 1), int(np.ptp(pts[:, 1]) + 1)


def key_points(key):
    return [[int(v) for v in p.split(",")] for p in key.split(";")]


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def mean_se(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), n=len(v))


def random_baseline(n=2000):
    rows = []
    for s in range(n):
        o = E.build_organism(0, random_genome(50_000 + s), 0, 0, 0)
        w, l = extent(np.round(np.c_[o.rx, o.ry] / E.CELL_SCALE).astype(int))
        rows.append(dict(cells=len(o.u), width=w, length=l, aspect=l / w, full_width=float(w == E.BODY_GRID),
                         bnd_frac=float(o.is_boundary.mean())))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def seed_stats(run, t_lo):
    snaps = run["snaps"]
    grid = run["meta"]["constants"].get("BODY_GRID", E.BODY_GRID)
    late = [s for s in snaps if s["tick"] > t_lo]
    orgs = [o for s in late for o in s["orgs"]]
    adults = [o for o in orgs if o["age"] >= 2 * E.MIN_AGE]
    ext = [extent(key_points(o["body"])) for o in orgs]
    last = late[-1]["orgs"]
    bodies = Counter(o["body"] for o in last)
    deaths = [d for d in run["deaths"] if d["tick"] > t_lo]
    rate = [d["eaten"] / max(d["age"], 1) for d in deaths]
    return dict(
        cells_traj={s["tick"]: float(np.mean([o["n_cells"] for o in s["orgs"]])) for s in snaps},
        cells=float(np.mean([o["n_cells"] for o in orgs])),
        width=float(np.mean([w for w, _ in ext])),
        length=float(np.mean([l for _, l in ext])),
        aspect=float(np.mean([l / w for w, l in ext])),
        full_width=float(np.mean([w == grid for w, _ in ext])),
        bnd_frac=float(np.mean([o["n_boundary"] / o["n_cells"] for o in orgs])),
        speed=float(np.mean([o["speed"] for o in adults])),
        turn=float(np.mean([o["turn"] for o in adults])),
        mean_act=float(np.mean([o["mean_act"] for o in orgs])),
        w_balance=float(np.mean([(o["w_pos"] + o["w_neg"]) / max(o["w_pos"] - o["w_neg"], 1e-9) for o in orgs])),
        sigma=float(np.mean([o["sigma"] for o in orgs])),
        top_body_share=bodies.most_common(1)[0][1] / len(last),
        n_bodies=len(bodies),
        n_roots=len({o["root"] for o in last}),
        starve_share=float(np.mean([d["cause"] == "starvation" for d in deaths])),
        death_age=float(np.mean([d["age"] for d in deaths])),
        gen_max=max(o["gen"] for o in last),
        rho_cells_intake=spearman([d["n_cells"] for d in deaths], rate),
        rho_speed_intake=spearman([d["speed"] for d in deaths], rate),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--late", type=int, default=90000)
    a = ap.parse_args()
    root = Path(a.dir)
    runs = {s: read_run(p) for s, p in run_paths(root).items()}
    per = {s: seed_stats(r, a.late) for s, r in sorted(runs.items())}
    keys = [k for k in next(iter(per.values())) if k != "cells_traj"]
    res = dict(late=a.late, baseline=random_baseline(), seeds=per,
               summary={k: mean_se([p[k] for p in per.values()]) for k in keys})
    with open(root / "patterns.json", "w") as f:
        json.dump(res, f, indent=1)

    print("random-genome baseline:", ", ".join(f"{k}={v:.2f}" for k, v in res["baseline"].items()))
    for k in keys:
        s = res["summary"][k]
        print(f"{k:17s} {s['mean']:9.3f} ± {s['se']:6.3f}   per-seed {[round(p[k], 2) for p in per.values()]}")


if __name__ == "__main__":
    main()
