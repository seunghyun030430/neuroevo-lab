"""Mechanism analysis of the damage-aging runs.

Usage: uv run python scripts/embodied_aging_mechanism.py results/embodied_aging_draft results/embodied_aging_compete

From the linked runs (<draft>/link_{evo,inert}, late window = tick > half the run):
- death causes and the share of deaths before MIN_AGE
- per-organism energy-optimal repair: minimizes upkeep (1 + D) * c0 + REPAIR_COST * r with D at its
  stable equilibrium for the organism's mean speed (used as thrust); and the change in upkeep for
  repair 0.1 / 0.44 / 0.9 versus 0.5, as a fraction of the organism's energy surplus at 0.5
- reproductive value: mean lifetime offspring of a newborn versus mean remaining offspring of a
  parent right after a birth (birth ages interpolated from 1000-tick snapshots)
From the neutral-marker competition (<compete>/s1.0/neutral): effective population size from the
variance of the final marker frequency, Ne = gens / -ln(1 - var / (p0 (1 - p0))).
Writes <draft>/mechanism.json.
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.embodied as E  # noqa: E402

R = sys.argv[1]

def d_eq(I, r):
    # stable (smaller) root of r D (1-D) = I; runaway -> 1
    if r <= 0 or I > r / 4: return 1.0
    return (1 - math.sqrt(1 - 4 * I / r)) / 2

out = {}
for cond in ['link_evo', 'link_inert']:
    causes, juv, life_children = [], [], []
    ropt, intake_m, cost_m, dC_mid, dC_low, dC_high, hz = [], [], [], [], [], [], []
    v_new, v_par, frac_children_by_age = [], [], []
    for k in range(10):
        d = json.load(open(f'{R}/{cond}/seed{k}.json'))
        late = d['meta']['ticks'] // 2
        deaths = [x for x in d['deaths'] if x['tick'] > late]
        causes += [x['cause'] for x in deaths]
        juv += [x['age'] < E.MIN_AGE for x in deaths]
        # ---- energy-optimal repair per living organism at last snapshot
        for o in d['snaps'][-1]['orgs']:
            if o['age'] < 200: continue
            th = o['speed']
            c0 = 0.0007 + 0.00009 * o['n_cells'] + 0.0012 * th * th
            I = E.DMG_BASE + E.DMG_ACT * th * th
            grid = np.linspace(0.01, 1, 100) * E.REPAIR_MAX
            C = np.array([c0 * (1 + E.DMG_COST * d_eq(I, r)) + E.REPAIR_COST * r for r in grid])
            ropt.append(grid[C.argmin()] / E.REPAIR_MAX)
            f = lambda u: c0 * (1 + E.DMG_COST * d_eq(I, u * E.REPAIR_MAX)) + E.REPAIR_COST * u * E.REPAIR_MAX
            intake = o['eaten'] * 0.22 / o['age']
            intake_m.append(intake); cost_m.append(f(0.5))
            surplus = max(intake - f(0.5), 1e-6)
            dC_mid.append((f(0.44) - f(0.5)) / surplus)
            dC_low.append((f(0.1) - f(0.5)) / surplus)
            dC_high.append((f(0.9) - f(0.5)) / surplus)
            hz.append(E.DMG_HAZARD * d_eq(I, 0.5 * E.REPAIR_MAX) ** E.DMG_HAZARD_EXP)
        # ---- reproductive value: newborn vs parent right after a birth
        hist = {}
        for s in d['snaps']:
            for o in s['orgs']:
                hist.setdefault(o['oid'], []).append((o['age'], o['n_children']))
        for x in deaths:
            if x['tick'] - x['age'] <= late: continue  # born inside late window only
            n = x['n_children']
            v_new.append(n)
            pts = [(0, 0)] + hist.get(x['oid'], []) + [(x['age'], n)]
            ages, cum = zip(*sorted(pts))
            for j in range(1, n + 1):
                v_par.append(n - j)
            for j in range(1, n + 1):
                frac_children_by_age.append(float(np.interp(j - 0.5, cum, ages)))
    c = np.array(causes)
    out[cond] = dict(
        starvation=float((c == 'starvation').mean()), damage=float((c == 'damage').mean()),
        juvenile_death=float(np.mean(juv)),
        r_opt_mean=float(np.mean(ropt)), r_opt_q=np.percentile(ropt, [10, 50, 90]).round(3).tolist(),
        intake=float(np.mean(intake_m)), cost_mid=float(np.mean(cost_m)),
        rel_surplus_change_r044=float(np.median(dC_mid)), r01=float(np.median(dC_low)), r09=float(np.median(dC_high)),
        dmg_hazard_per_tick_mid=float(np.median(hz)),
        v_newborn=float(np.mean(v_new)), v_parent_after_birth=float(np.mean(v_par)),
        newborns=len(v_new), births=len(v_par),
        frac_zero_children=float(np.mean(np.array(v_new) == 0)),
        birth_age_median=float(np.median(frac_children_by_age)),
    )
runs = [json.load(open(f)) for f in sorted(Path(sys.argv[2], 's1.0', 'neutral').glob('seed*.json'))]
p0 = [r['snaps'][0]['A']['n'] / (r['snaps'][0]['A']['n'] + r['snaps'][0]['B']['n']) for r in runs]
p1 = [r['snaps'][-1]['A']['n'] / max(r['snaps'][-1]['A']['n'] + r['snaps'][-1]['B']['n'], 1) for r in runs]
gen_time = np.mean([r['meta']['ticks'] * np.mean([s['A']['n'] + s['B']['n'] + s['other']['n'] for s in r['snaps']])
                    / sum(r['births'].values()) for r in runs])
gens = runs[0]['meta']['ticks'] / gen_time
var = float(np.var(np.array(p1) - np.array(p0), ddof=1))
pq = float(np.mean([p * (1 - p) for p in p0]))
out['neutral_marker'] = dict(gens=float(gens), var_final=var, ne=float(gens / -math.log(1 - var / pq)),
                             census=float(np.mean([r['snaps'][-1]['A']['n'] + r['snaps'][-1]['B']['n'] for r in runs])))
for k, v in out.items():
    print(k); [print('  ', a, b) for a, b in v.items()]
json.dump(out, open(Path(R) / 'mechanism.json', 'w'), indent=1)
