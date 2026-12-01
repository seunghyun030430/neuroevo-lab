"""Behaviour assay for state-driven body hormones: does the same evolved population behave
differently when its hormone follows its state than when the hormone is held at its mean?

For each seed run in --dir, the organisms of the snapshot at --tick are put at random positions
and headings, with their recorded energies, in a fresh world of the same food settings, with
reproduction, aging and abiogenesis off, and run for --ticks ticks under three conditions:
  dyn    hormone as in the run (HORMONE_SRC hunger or meal, state-driven)
  yoke   each organism's hormone is driven by the state input of another living organism of the
         assay (random partner, replaced when it dies): same signal statistics and gland, no link
         to its own state. dyn - yoke is what the hormone's information about the body's own
         state is worth
  clamp  state input held at its mean over the dyn assay (HORMONE_STATE_FIX): every body keeps
         its own gland strength and mean level, the state dynamics are gone
  off    HORMONE_GAIN 0
Same world seed, positions and genomes in all conditions (--reps world seeds per run, averaged), so the dyn - clamp difference is what the
state dynamics of the hormone change in behaviour (it also contains the effect of holding the
gain at its mean level rather than near zero most of the time, which yoke does not). --src / --decay apply a hormone source to runs
evolved without one (a naive baseline for the same contrast).

Measured over ticks (--warm, --ticks], per organism-tick: intake, starvation, step speed, |turn|,
the within-organism correlation of energy with speed and with |turn|, and speed and |turn| by
ticks since the last meal (area-restricted search: more turning right after a meal).

Usage: uv run python scripts/hormone_assay.py --dir results/hormone_state/patch8/meal_on
Writes <dir>/assay.json (or --out) and prints mean +- s.e. over seeds with paired diffs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import src.embodied as E  # noqa: E402
from sense_ablation_analyze import load, paired, summarize  # noqa: E402
from taxis_assay import genome_from_record  # noqa: E402

LAG_BINS = ((1, 10), (11, 25), (26, 50), (51, 100), (101, 10 ** 9))   # ticks since last meal


def within_corr(a, b, alive, min_n=200):
    """Mean over organisms of the Pearson correlation of a and b across that organism's ticks."""
    rs = []
    for k in range(a.shape[1]):
        m = alive[:, k]
        if m.sum() < min_n:
            continue
        x, y = a[m, k], b[m, k]
        if x.std() > 1e-12 and y.std() > 1e-12:
            rs.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(rs)) if rs else float("nan")


def within_cv(h, alive, min_n=200):
    """Mean over organisms of the coefficient of variation of h across that organism's ticks."""
    cv = [h[alive[:, k], k].std() / h[alive[:, k], k].mean() for k in range(h.shape[1])
          if alive[:, k].sum() >= min_n and h[alive[:, k], k].mean() > 0]
    return float(np.mean(cv)) if cv else 0.0


def run_assay(run, tick, ticks, warm, gain, state_fix, rep, yoke=False):
    c = run["meta"]["constants"]
    for k in ("FOOD_PATCHES", "FOOD_PATCH_SD", "FOOD_PATCH_LIFE", "N_FOOD", "FOOD_REGROW", "HORMONE_DECAY",
              "HORMONE_SRC", "BODY_MAX_CELLS"):
        setattr(E, k, c[k])
    E.HORMONE_GAIN = gain
    E.HORMONE_STATE_FIX = state_fix
    E.HORMONE_FIX = -1.0
    E.REPRO_TH = 2.0          # no births
    E.MAX_AGE = 10 ** 9       # no aging deaths
    E.N_MIN = 0               # no abiogenesis
    snap = next(s for s in run["snaps"] if s["tick"] == tick)
    wseed = 10_000 + 100 * run["meta"]["seed"] + rep
    w = E.EmbodiedWorld(seed=wseed, n_init=0)
    rng = np.random.default_rng(wseed)
    orgs = []
    for k, r in enumerate(snap["orgs"]):
        x, y = rng.uniform(4.0, E.WORLD_SIZE - 4.0, 2)
        o = E.build_organism(k, genome_from_record(r), x, y, rng.uniform(-np.pi, np.pi), energy=r["energy"])
        o.age = E.MIN_AGE
        orgs.append(o)
    w.orgs = list(orgs)
    w.next_oid = len(orgs)
    w.step()                  # binds slots
    slot = np.array([o._slot for o in orgs])
    b = w._buf
    n = len(orgs)
    en = np.full((ticks, n), np.nan)
    hor = np.full((ticks, n), np.nan)
    spd = np.full((ticks, n), np.nan)
    trn = np.full((ticks, n), np.nan)
    ate = np.zeros((ticks, n), bool)
    alive = np.zeros((ticks, n), bool)
    prev = {f: b[f][slot].copy() for f in ("odo", "turn", "eaten")}
    part = np.roll(rng.permutation(n), 1) if yoke else None
    is_alive = np.ones(n, bool)
    for t in range(ticks):
        if yoke:
            living = np.flatnonzero(is_alive)
            for k in living:
                if not is_alive[part[k]] and len(living) > 1:
                    j = k
                    while j == k:
                        j = living[rng.integers(len(living))]
                    part[k] = j
            w._yoke[slot[living]] = slot[part[living]]
        w.step()
        al = np.array([o._slot >= 0 for o in orgs])
        is_alive = al
        cur = {f: b[f][slot].copy() for f in ("odo", "turn", "eaten")}
        alive[t] = al
        en[t, al] = b["energy"][slot][al]
        hor[t, al] = b["hormone"][slot][al]
        spd[t, al] = (cur["odo"] - prev["odo"])[al]
        trn[t, al] = (cur["turn"] - prev["turn"])[al]
        ate[t, al] = (cur["eaten"] > prev["eaten"])[al]
        prev = cur
    win = slice(warm, ticks)
    en, hor, spd, trn, ate, alive = en[win], hor[win], spd[win], trn[win], ate[win], alive[win]
    since = np.full(alive.shape, 10 ** 9)      # ticks since the last meal (in the window)
    last = np.full(n, -10 ** 12)    # no meal yet in the window: excluded from the lag bins
    for t in range(alive.shape[0]):
        since[t] = t - last
        last[ate[t]] = t
    out = dict(
        intake=float(ate[alive].mean() * 1000.0),
        starved=float(1.0 - alive[-1].mean()),
        speed=float(spd[alive].mean()),
        turn=float(trn[alive].mean()),
        H=float(hor[alive].mean()),
        H_cv=within_cv(hor, alive),
        r_H_energy=within_corr(hor, en, alive),
        r_energy_speed=within_corr(en, spd, alive),
        r_energy_turn=within_corr(en, trn, alive),
    )
    for lo, hi in LAG_BINS:
        m = alive & (since >= lo) & (since <= hi)
        tag = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        out[f"turn_{tag}"] = float(trn[m].mean()) if m.any() else float("nan")
        out[f"speed_{tag}"] = float(spd[m].mean()) if m.any() else float("nan")
    out["ars_turn"] = out["turn_1-10"] - out["turn_51-100"]
    out["ars_speed"] = out["speed_1-10"] - out["speed_51-100"]
    # mean state input over the window, for the clamp: hunger 1 - energy, meal eats / decay
    src = E.HORMONE_SRC
    out["state_mean"] = (float(1.0 - en[alive].mean()) if src == 1
                         else float(ate[alive].mean() / E.HORMONE_DECAY) if src == 2 else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tick", type=int, default=50000)
    ap.add_argument("--ticks", type=int, default=1200)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--src", type=int, default=None, help="override HORMONE_SRC (naive baseline)")
    ap.add_argument("--decay", type=float, default=None, help="override HORMONE_DECAY")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = load(a.dir)
    for r in runs.values():
        if a.src is not None:
            r["meta"]["constants"]["HORMONE_SRC"] = a.src
        if a.decay is not None:
            r["meta"]["constants"]["HORMONE_DECAY"] = a.decay
    seeds = sorted(runs)
    rows = {c: [] for c in ("dyn", "yoke", "clamp", "off")}
    for s in seeds:
        per = {c: [] for c in rows}
        for rep in range(a.reps):
            dyn = run_assay(runs[s], a.tick, a.ticks, a.warm, a.gain, -1.0, rep)
            per["dyn"].append(dyn)
            per["yoke"].append(run_assay(runs[s], a.tick, a.ticks, a.warm, a.gain, -1.0, rep, yoke=True))
            per["clamp"].append(run_assay(runs[s], a.tick, a.ticks, a.warm, a.gain, dyn["state_mean"], rep))
            per["off"].append(run_assay(runs[s], a.tick, a.ticks, a.warm, 0.0, -1.0, rep))
        for c in rows:
            rows[c].append({k: float(np.nanmean([r[k] for r in per[c]])) for k in per[c][0]})
        print(f"seed {s} done", flush=True)
    keys = [k for k in rows["dyn"][0] if np.isfinite([r[k] for c in rows for r in rows[c]]).all()]
    res = dict(dir=a.dir, tick=a.tick, window=[a.warm, a.ticks], seeds=seeds, src_override=a.src,
               decay_override=a.decay,
               conditions={c: summarize([{k: r[k] for k in keys} for r in v]) for c, v in rows.items()},
               diff={f"{x}-{y}": {k: paired(rows[y], rows[x], k) for k in keys}
                     for x, y in (("dyn", "yoke"), ("dyn", "clamp"), ("dyn", "off"), ("yoke", "off"),
                                  ("clamp", "off"))},
               per_seed=rows)
    out = Path(a.out) if a.out else Path(a.dir) / "assay.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{'metric':16s}" + "".join(f"{c:>17s}" for c in rows) + "".join(f"{d:>24s}" for d in res["diff"]))
    for k in keys:
        cells = "".join(f"{res['conditions'][c][k]['mean']:10.4f}±{res['conditions'][c][k]['se']:6.4f}" for c in rows)
        ds = "".join(f"{res['diff'][d][k]['mean']:+11.4f}±{res['diff'][d][k]['se']:6.4f}({res['diff'][d][k]['n_negative']:2d}-)"
                     for d in res["diff"])
        print(f"{k:16s}{cells}{ds}")


if __name__ == "__main__":
    main()
