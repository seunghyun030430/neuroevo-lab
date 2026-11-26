"""Oracle verification: test whether the ecosystem naturally selects for lifetime learning.

Usage:
    uv run python -m src.oracle --seeds 10 --T 15000
"""
import argparse
import time

import numpy as np

from .constants import FLIP_PERIOD, N_STRATS, STRAT_BLIND, STRAT_FIXED, STRAT_ORACLE
from .sim import run_eco
from .world import make_world, sample_spawns

NAMES = {STRAT_ORACLE: "Oracle", STRAT_BLIND: "Blind", STRAT_FIXED: "Fixed"}


def run_sympatric(seed, T=15000, n_each=10, flip_period=FLIP_PERIOD, sample_every=250):
    w = make_world(seed, T=T, flip_period=flip_period)
    n0 = n_each * N_STRATS
    init_strat = np.repeat(np.arange(N_STRATS, dtype=np.int32), n_each)
    xs, ys, hds = sample_spawns(w["sdf"], n0, seed + 10_000)
    return run_eco(w["sdf"], w["food_pos"], w["food_type"], w["tables"], w["flip_period"],
                   init_strat, xs, ys, hds, seed + 20_000, T, sample_every)


def run_allopatric(strat_id, seed, T=15000, n_init=30, flip_period=FLIP_PERIOD, sample_every=250):
    w = make_world(seed, T=T, flip_period=flip_period)
    init_strat = np.full(n_init, strat_id, dtype=np.int32)
    xs, ys, hds = sample_spawns(w["sdf"], n_init, seed + 10_000)
    return run_eco(w["sdf"], w["food_pos"], w["food_type"], w["tables"], w["flip_period"],
                   init_strat, xs, ys, hds, seed + 20_000, T, sample_every)


def _toxic_share(tord, nord, start_bin, end_bin):
    t = tord[start_bin:end_bin].sum()
    n = nord[start_bin:end_bin].sum()
    return float(t / (t + n)) if (t + n) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--T", type=int, default=15000)
    ap.add_argument("--flip", type=int, default=FLIP_PERIOD)
    args = ap.parse_args()

    # Warm up JIT
    run_sympatric(0, T=50, flip_period=args.flip)

    t0 = time.time()
    sym_final = np.zeros((args.seeds, N_STRATS), dtype=np.float64)
    sym_share = np.zeros((args.seeds, N_STRATS), dtype=np.float64)
    sym_births = np.zeros((args.seeds, N_STRATS), dtype=np.int64)
    sym_early_tox = np.zeros((args.seeds, N_STRATS), dtype=np.float64)
    sym_late_tox = np.zeros((args.seeds, N_STRATS), dtype=np.float64)

    for s in range(args.seeds):
        pop, births, _, tord, nord = run_sympatric(s, T=args.T, flip_period=args.flip)
        last = pop[-1].astype(np.float64)
        sym_final[s] = last
        tot = last.sum()
        sym_share[s] = last / tot if tot > 0 else 0.0
        sym_births[s] = births
        for st in range(N_STRATS):
            sym_early_tox[s, st] = _toxic_share(tord[st], nord[st], 0, 1)
            sym_late_tox[s, st] = _toxic_share(tord[st], nord[st], 2, 5)
    sym_sec = (time.time() - t0) / args.seeds

    allo_final = np.zeros((N_STRATS, args.seeds), dtype=np.float64)
    allo_mean = np.zeros((N_STRATS, args.seeds), dtype=np.float64)
    allo_extinct = np.zeros(N_STRATS, dtype=np.int32)
    for st in range(N_STRATS):
        for s in range(args.seeds):
            pop, _, _, _, _ = run_allopatric(st, s, T=args.T, flip_period=args.flip)
            series = pop[:, st]
            allo_final[st, s] = series[-1]
            allo_mean[st, s] = series[len(series) // 2:].mean()
            if series[-1] == 0:
                allo_extinct[st] += 1

    print(f"\n=== Oracle Ecosystem Verification ({args.seeds} seeds, T={args.T}, flip={args.flip}) ===")
    print(f"Speed: {sym_sec:.3f} s / run ({args.T / max(sym_sec, 1e-6):,.0f} ticks/s)\n")

    print("[1] Sympatric Competition (10 Oracle + 10 Blind + 10 Fixed)")
    print(f"{'Strategy':<10} {'Final Pop':>12} {'Share':>12} {'Births':>10} {'Tox(1-3)':>10} {'Tox(7+)':>10}")
    for st in range(N_STRATS):
        fp_m, fp_se = sym_final[:, st].mean(), sym_final[:, st].std() / np.sqrt(args.seeds)
        sh_m, sh_se = sym_share[:, st].mean(), sym_share[:, st].std() / np.sqrt(args.seeds)
        b_m = sym_births[:, st].mean()
        et = np.nanmean(sym_early_tox[:, st])
        lt = np.nanmean(sym_late_tox[:, st])
        print(f"{NAMES[st]:<10} {fp_m:6.1f} ± {fp_se:4.1f} {sh_m*100:5.1f}% ± {sh_se*100:3.1f} {b_m:10.1f} {et:10.3f} {lt:10.3f}")

    print("\n[2] Allopatric Viability (30 solo agents per strategy)")
    print(f"{'Strategy':<10} {'Final Pop':>12} {'2nd-Half Mean':>15} {'Extinctions':>13}")
    for st in range(N_STRATS):
        fp_m, fp_se = allo_final[st].mean(), allo_final[st].std() / np.sqrt(args.seeds)
        hm_m, hm_se = allo_mean[st].mean(), allo_mean[st].std() / np.sqrt(args.seeds)
        print(f"{NAMES[st]:<10} {fp_m:6.1f} ± {fp_se:4.1f} {hm_m:7.1f} ± {hm_se:5.1f} {allo_extinct[st]:8d} / {args.seeds}")

    g1 = sym_share[:, STRAT_ORACLE].mean() >= 0.80
    g2 = np.nanmean(sym_late_tox[:, STRAT_ORACLE]) < 0.15
    g3 = allo_final[STRAT_ORACLE].mean() > allo_final[STRAT_BLIND].mean() and allo_final[STRAT_ORACLE].mean() > allo_final[STRAT_FIXED].mean()
    g4 = sym_sec < 2.0
    print("\n[Gates]")
    print(f"  Gate 1 (Oracle sympatric share >= 80%): {'PASS' if g1 else 'FAIL'} ({sym_share[:, STRAT_ORACLE].mean()*100:.1f}%)")
    print(f"  Gate 2 (Oracle toxic share 7+ < 0.15) : {'PASS' if g2 else 'FAIL'} ({np.nanmean(sym_late_tox[:, STRAT_ORACLE]):.3f})")
    print(f"  Gate 3 (Oracle allopatric > controls) : {'PASS' if g3 else 'FAIL'}")
    print(f"  Gate 4 (Speed < 2.0 s/run)            : {'PASS' if g4 else 'FAIL'} ({sym_sec:.3f}s)")


if __name__ == "__main__":
    main()
