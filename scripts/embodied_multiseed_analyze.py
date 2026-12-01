"""Analyse results/embodied_10seed/seed*.json(.xz) produced by scripts/embodied_multiseed.py.

Writes summary.json + figures into the same directory and prints a text summary.
Usage: uv run python -m scripts.embodied_multiseed_analyze --dir results/embodied_10seed
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.genome import random_genome
from src.embodied import build_organism
from scripts.runio import read_run, run_paths

PHEN = ["n_cells", "n_boundary", "radius", "n_edges", "w_pos", "w_neg", "speed", "turn", "sigma"]


def load(d):
    runs = []
    for p in run_paths(d).values():
        runs.append(read_run(p))
    return runs


def timeseries(run):
    snaps = run["snaps"]
    ts = dict(tick=[], pop=[], gen_max=[], gen_mean=[], n_roots=[], dom_share=[], dom_root=[], abio=[],
              births=[], dna_spread=[], dna_centroid=[])
    for s in snaps:
        orgs = s["orgs"]
        roots = Counter(o["root"] for o in orgs)
        r, c = roots.most_common(1)[0]
        dna = np.array([o["dna"] for o in orgs])
        cen = dna.mean(0)
        ts["tick"].append(s["tick"]); ts["pop"].append(len(orgs))
        ts["gen_max"].append(max(o["gen"] for o in orgs)); ts["gen_mean"].append(np.mean([o["gen"] for o in orgs]))
        ts["n_roots"].append(len(roots)); ts["dom_share"].append(c / len(orgs)); ts["dom_root"].append(r)
        ts["abio"].append(s["abio"]); ts["births"].append(s["births"])
        ts["dna_spread"].append(float(np.linalg.norm(dna - cen, axis=1).mean()))
        ts["dna_centroid"].append(cen)
    return {k: np.array(v) for k, v in ts.items()}


def convergence_tick(ts, share=0.95, window=10):
    """First tick after which the dominant founder lineage keeps >= share for the rest of the run
    and no abiogenesis respawn happens afterwards (window snapshots minimum)."""
    n = len(ts["tick"])
    abio_flat = np.r_[np.diff(ts["abio"]) == 0, True]
    ok = (ts["dom_share"] >= share) & (ts["dom_root"] == ts["dom_root"][-1]) & abio_flat
    # last index where ok is False
    bad = np.flatnonzero(~ok)
    start = 0 if len(bad) == 0 else bad[-1] + 1
    if n - start < window:
        return None
    return int(ts["tick"][start])


def random_baseline(n=600):
    rows = []
    for s in range(n):
        o = build_organism(0, random_genome(10_000 + s), 0, 0, 0)
        w = o.W_net
        rows.append(dict(n_cells=len(o.u), n_boundary=int(o.is_boundary.sum()), radius=o.radius,
                         n_edges=int((w != 0).sum()), w_pos=float(w[w > 0].sum()), w_neg=float(w[w < 0].sum())))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/embodied_10seed")
    ap.add_argument("--late", type=float, default=0.25, help="fraction of the run treated as converged window")
    a = ap.parse_args()
    out = Path(a.dir)
    runs = load(out)
    base = random_baseline()

    summary = dict(seeds=[], baseline={k: [float(v.mean()), float(np.median(v))] for k, v in base.items()})
    late_centroids, late_bodies = [], []
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    for run in runs:
        seed = run["meta"]["seed"]
        ts = timeseries(run)
        T = ts["tick"][-1]
        lo = T * (1 - a.late)
        late = [s for s in run["snaps"] if s["tick"] > lo]
        orgs = [o for s in late for o in s["orgs"]]
        dom = Counter(o["root"] for o in late[-1]["orgs"]).most_common(1)[0][0]
        deaths_late = [d for d in run["deaths"] if d["tick"] > lo]
        deaths_g0 = [d for d in run["deaths"] if d["gen"] == 0]
        bodies = Counter(o["body"] for o in orgs)
        top_body, top_cnt = bodies.most_common(1)[0]
        cen = np.mean([o["dna"] for o in orgs], 0)
        late_centroids.append(cen)
        late_bodies.append(top_body)
        gen_rate = (ts["gen_mean"][-1] - ts["gen_mean"][np.searchsorted(ts["tick"], lo)]) / (T - lo) * 1000
        abio_late = int(ts["abio"][-1] - ts["abio"][np.searchsorted(ts["tick"], lo)])

        def m(key, src=orgs):
            v = np.array([o[key] for o in src], float)
            return [float(v.mean()), float(v.std())] if len(v) else [None, None]

        eat_rate = np.array([o["eaten"] / max(o["age"], 1) * 1000 for o in orgs if o["age"] > 100])
        rec = dict(
            seed=seed, ticks=int(T), conv_tick=convergence_tick(ts), dominant_root=int(dom),
            dominant_root_born=("founder" if dom < run["meta"]["n_init"] else "abiogenesis respawn"),
            pop_late=m("pop", [{"pop": len(s["orgs"])} for s in late]),
            gen_max_final=int(ts["gen_max"][-1]), gen_per_1k_ticks=float(gen_rate), abio_total=int(ts["abio"][-1]),
            abio_late=abio_late, n_roots_late=float(np.mean(ts["n_roots"][ts["tick"] > lo])),
            dna_spread_late=float(np.mean(ts["dna_spread"][ts["tick"] > lo])),
            top_body_share=top_cnt / len(orgs), n_body_types_late=len(bodies), top_body=top_body,
            eat_per_1k=[float(eat_rate.mean()), float(eat_rate.std())] if len(eat_rate) else [None, None],
            lifespan_late=m("age", deaths_late), children_late=m("n_children", deaths_late),
            old_age_frac_late=(float(np.mean([d["cause"] == "old_age" for d in deaths_late])) if deaths_late else None),
            g0_lifespan=m("age", deaths_g0), g0_children=m("n_children", deaths_g0), g0_speed=m("speed", deaths_g0),
            g0_eat=m("eaten", deaths_g0), dna_centroid=cen.tolist(),
        )
        for k in PHEN:
            rec[k] = m(k)
        summary["seeds"].append(rec)

        axs[0, 0].plot(ts["tick"], ts["pop"], lw=0.8, label=f"s{seed}")
        axs[0, 1].plot(ts["tick"], ts["gen_mean"], lw=0.8)
        axs[0, 2].plot(ts["tick"], ts["dom_share"], lw=0.8)
        axs[1, 0].plot(ts["tick"], ts["abio"], lw=0.8)
        axs[1, 1].plot(ts["tick"], ts["dna_spread"], lw=0.8)
        axs[1, 2].plot(ts["tick"], [np.mean([o["n_cells"] for o in s["orgs"]]) for s in run["snaps"]], lw=0.8)
    for ax, t in zip(axs.flat, ["population", "mean generation", "dominant founder-lineage share",
                                "cumulative abiogenesis respawns", "genome spread (mean L2 to centroid)", "mean cell count"]):
        ax.set_title(t); ax.set_xlabel("tick"); ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "timeseries.png", dpi=120)

    C = np.array(late_centroids)
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    spreads = np.array([r["dna_spread_late"] for r in summary["seeds"]])
    rnd = np.array([np.concatenate([d.W.ravel(), d.b.ravel()]) for d in (random_genome(20_000 + i) for i in range(200))])
    rnd_pair = float(np.linalg.norm(rnd[:, None] - rnd[None], axis=-1)[np.triu_indices(200, 1)].mean())
    cosm = (C / np.linalg.norm(C, axis=1, keepdims=True)) @ (C / np.linalg.norm(C, axis=1, keepdims=True)).T
    summary["cross_seed"] = dict(
        centroid_pairwise_L2_mean=float(D[np.triu_indices(len(C), 1)].mean()),
        within_seed_spread_mean=float(spreads.mean()), random_dna_pairwise_L2=rnd_pair,
        centroid_cos=cosm.tolist(), centroid_L2=D.tolist(),
        per_param_mean=C.mean(0).tolist(), per_param_sd=C.std(0).tolist(),
        same_top_body=Counter(late_bodies).most_common(3),
    )
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    # Figure 2: genome centroids heatmap + body shapes
    names = [f"W{r}{c}" for r in ["g", "u", "v"] for c in ["|x|", "y", "nu", "nv"]] + ["bg", "bu", "bv"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw=dict(width_ratios=[2, 1]))
    im = axs[0].imshow(C, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    axs[0].set_xticks(range(15), names, rotation=60); axs[0].set_yticks(range(len(C)), [f"seed{r['seed']}" for r in summary["seeds"]])
    axs[0].set_title("converged genome centroid per seed (last 25% of run)"); fig.colorbar(im, ax=axs[0])
    im2 = axs[1].imshow(cosm, cmap="RdBu_r", vmin=-1, vmax=1)
    axs[1].set_title("cosine similarity between seed centroids"); fig.colorbar(im2, ax=axs[1])
    fig.tight_layout(); fig.savefig(out / "dna_centroids.png", dpi=120)

    fig, axs = plt.subplots(2, 5, figsize=(15, 6.5))
    for ax, r in zip(axs.flat, summary["seeds"]):
        pts = np.array([[int(v) for v in p.split(",")] for p in r["top_body"].split(";")])
        ax.scatter(pts[:, 0], pts[:, 1], s=260, marker="s", c="tab:green", edgecolors="k")
        ax.annotate("", xy=(0, pts[:, 1].max() + 1.2), xytext=(0, pts[:, 1].max() + 0.2),
                    arrowprops=dict(arrowstyle="->", color="tab:red"))
        ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_title(f"seed{r['seed']}: {len(pts)} cells, {r['top_body_share']:.0%}", fontsize=9)
    fig.suptitle("most common converged body plan per seed (red arrow = forward)")
    fig.tight_layout(); fig.savefig(out / "bodies.png", dpi=120)

    # Print compact table
    print(f"random-genome baseline: " + ", ".join(f"{k}={v[0]:.2f}" for k, v in summary["baseline"].items()))
    hdr = "seed conv_tick genF gen/1k abio abioL roots pop cells bnd edges w+ w- speed turn eat/1k life kids oldage sigma bodyshare nbodies dom"
    print(hdr)
    for r in summary["seeds"]:
        print(f"{r['seed']:>4} {str(r['conv_tick']):>9} {r['gen_max_final']:>4} {r['gen_per_1k_ticks']:.2f} {r['abio_total']:>4} {r['abio_late']:>4} "
              f"{r['n_roots_late']:.1f} {r['pop_late'][0]:.1f} {r['n_cells'][0]:.1f} {r['n_boundary'][0]:.1f} {r['n_edges'][0]:.1f} "
              f"{r['w_pos'][0]:.1f} {r['w_neg'][0]:.1f} {r['speed'][0]:.3f} {r['turn'][0]:.3f} {r['eat_per_1k'][0]:.2f} "
              f"{r['lifespan_late'][0]:.0f} {r['children_late'][0]:.2f} {r['old_age_frac_late']:.2f} {r['sigma'][0]:.3f} "
              f"{r['top_body_share']:.2f} {r['n_body_types_late']} {r['dominant_root_born']}")
    print("gen0 founders/respawns: life", np.mean([r["g0_lifespan"][0] for r in summary["seeds"]]),
          "kids", np.mean([r["g0_children"][0] for r in summary["seeds"]]),
          "speed", np.mean([r["g0_speed"][0] for r in summary["seeds"]]),
          "eaten", np.mean([r["g0_eat"][0] for r in summary["seeds"]]))
    cs = summary["cross_seed"]
    print("cross-seed centroid L2 mean", round(cs["centroid_pairwise_L2_mean"], 2), "within-seed spread", round(cs["within_seed_spread_mean"], 2),
          "random pair L2", round(cs["random_dna_pairwise_L2"], 2))
    print("per-param mean", np.round(cs["per_param_mean"], 2)); print("per-param sd  ", np.round(cs["per_param_sd"], 2))
    print("cos matrix\n", np.round(np.array(cs["centroid_cos"]), 2))
    print("top bodies across seeds", [(b[:40], c) for b, c in cs["same_top_body"]])


if __name__ == "__main__":
    main()
