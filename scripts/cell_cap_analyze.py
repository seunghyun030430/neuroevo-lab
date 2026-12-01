"""Compare body cell caps (BODY_MAX_CELLS) from runs written by scripts/embodied_multiseed.py.

Expects <dir>/<world>/cap<N>/seed*.json(.xz) (e.g. results/cell_cap/uniform/cap20). Per seed, over the
late window (--late, end]: ecology metrics from sense_ablation_analyze.window_stats plus body-size
and body-shape diversity. Shape diversity is the effective number of distinct body shapes,
exp(Shannon entropy) over the `body` key, averaged over snapshots.

Usage: uv run python scripts/cell_cap_analyze.py --dir results/cell_cap [--late 30000]
Writes <dir>/summary.json and prints mean +- s.e. over seeds, with paired diffs vs the smallest cap.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sense_ablation_analyze import load, paired, summarize, window_stats  # noqa: E402


def eff_number(keys):
    c = np.array(list(Counter(keys).values()), float)
    p = c / c.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def body_stats(run, t_lo, t_hi):
    cap = run["meta"]["constants"]["BODY_MAX_CELLS"]
    snaps = [s for s in run["snaps"] if t_lo < s["tick"] <= t_hi]
    n = np.array([o["n_cells"] for s in snaps for o in s["orgs"]], float)
    return dict(
        at_cap=float((n == cap).mean()),
        cells_sd=float(np.mean([np.std([o["n_cells"] for o in s["orgs"]]) for s in snaps])),
        shapes_eff=float(np.mean([eff_number([o["body"] for o in s["orgs"]]) for s in snaps])),
        lineages=float(np.mean([len({o["root"] for o in s["orgs"]}) for s in snaps])),
        wall_s=run["meta"]["wall_s"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cell_cap")
    ap.add_argument("--late", type=int, default=30000)
    a = ap.parse_args()
    root = Path(a.dir)
    res = {}
    for wdir in sorted(p for p in root.iterdir() if p.is_dir()):
        caps = sorted((p for p in wdir.iterdir() if p.name.startswith("cap")), key=lambda p: int(p.name[3:]))
        runs = {p.name: load(p) for p in caps}
        seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
        t_end = runs[caps[0].name][seeds[0]]["meta"]["ticks"]
        rows = {c: [{**window_stats(r[s], a.late, t_end), **body_stats(r[s], a.late, t_end)} for s in seeds]
                for c, r in runs.items()}
        base = caps[0].name
        res[wdir.name] = dict(
            seeds=seeds, window=[a.late, t_end],
            caps={c: summarize(v) for c, v in rows.items()},
            diff_vs_base={c: {k: paired(rows[base], rows[c], k) for k in rows[base][0]} for c in rows if c != base},
        )
    with open(root / "summary.json", "w") as f:
        json.dump(res, f, indent=1)

    for world, blk in res.items():
        caps = list(blk["caps"])
        base = caps[0]
        print(f"\n== {world}: ticks {blk['window'][0]}-{blk['window'][1]}, seeds {blk['seeds']} ==")
        print(f"{'metric':13s}" + "".join(f"{c:>17s}" for c in caps)
              + "".join(f"{c + '-' + base:>24s}" for c in caps[1:]))
        for k in blk["caps"][base]:
            cells = "".join(f"{blk['caps'][c][k]['mean']:10.3f}±{blk['caps'][c][k]['se']:6.3f}" for c in caps)
            diffs = "".join(f"{blk['diff_vs_base'][c][k]['mean']:+11.3f}±{blk['diff_vs_base'][c][k]['se']:6.3f}"
                            f" ({blk['diff_vs_base'][c][k]['n_negative']:2d}-)" for c in caps[1:])
            print(f"{k:13s}{cells}{diffs}")


if __name__ == "__main__":
    main()
