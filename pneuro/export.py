"""Export champions' episodes + results into a self-contained interactive viewer.

For each showcase scenario one fixed world is generated; every architecture's
champion lives in that *same* world, so the viewer can switch brains at the same
tick. Traces are quantised to uint8 per channel and base64-encoded.

usage: python -m pneuro.export --runs runs --results results --out viewer/index.html
"""
import argparse
import base64
import glob
import json
import os

import numpy as np

from .constants import (CELL, COINC_TH, D_IN, DE, FOV, N_LOCAL, N_RAYS, N_TASTE, RAY_CH, TB_BAND, TURN_MAX, VIS,
                        W_FLIP0, W_ICEMAG, W_ICET, W_SAMP, W_SPER, W_SPH, W_TOFF, WSIZE)
from .models import LABELS, build_spec
from .sim import trace_episode
from .worlds import SCENARIO_LABELS, make_worlds

SHOWCASE = ["train", "ood_novel_foods", "ood_ice_age", "ood_frequent_flip", "ood_toxic_sparse",
            "ood_rugged"]
ORDER = ["pyr_hebb", "mlp", "pyr", "gru", "pyr_add", "mlp_hebb", "mlp_small"]
TEMPLATE = os.path.join(os.path.dirname(__file__), "viewer_template.html")


def q8(a):
    """Quantise a [T, C] float array to uint8 per channel -> json-able dict."""
    a = np.asarray(a, np.float32)
    if a.ndim == 1:
        a = a[:, None]
    lo = a.min(0)
    hi = a.max(0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    u = np.round((a - lo) / span * 255).astype(np.uint8)
    return dict(shape=list(a.shape), lo=lo.round(5).tolist(), hi=(lo + span).round(5).tolist(),
                b64=base64.b64encode(u.tobytes()).decode())


def grid8(g, lo=None, hi=None):
    g = np.asarray(g, np.float32)
    lo = float(g.min()) if lo is None else lo
    hi = float(g.max()) if hi is None else hi
    u = np.clip(np.round((g - lo) / max(hi - lo, 1e-9) * 255), 0, 255).astype(np.uint8)
    return dict(n=int(g.shape[0]), lo=lo, hi=hi, b64=base64.b64encode(u.tobytes()).decode())


def food_segments(tr_food, nf, ftype):
    """[slot, t0, t1, x, y, type] — food alive from t0 to t1 (exclusive) at (x, y)."""
    T = tr_food.shape[0]
    segs = []
    for f in range(nf):
        alive = tr_food[:, f, 2] > 0.5
        t = 0
        while t < T:
            if alive[t]:
                t0 = t
                x, y = tr_food[t, f, 0], tr_food[t, f, 1]
                while t < T and alive[t] and tr_food[t, f, 0] == x:
                    t += 1
                segs.append([f, t0, t, round(float(x), 2), round(float(y), 2), int(ftype[f])])
            else:
                t += 1
    return segs


def eat_events(tr_food, tr_agent, nf, ftype, tval):
    ev = []
    for f in range(nf):
        a = tr_food[:, f, 2] > 0.5
        for t in np.nonzero(a[:-1] & ~a[1:])[0]:
            reg = int(tr_agent[t, 8])
            ev.append([int(t), int(ftype[f]), round(float(tval[reg, ftype[f]]), 2)])
    return sorted(ev)


def champions(runs):
    best = {}
    for f in glob.glob(os.path.join(runs, "*", "champion.npz")):
        z = np.load(f, allow_pickle=True)
        a = str(z["arch"])
        if a not in best or float(z["val"]) > best[a][0]:
            best[a] = (float(z["val"]), z["params"], os.path.dirname(f))
    return best


def arch_meta(spec, params):
    m = dict(name=spec.name, label=LABELS[spec.name], n_params=spec.n_params,
             dims=spec.dims.tolist())
    P = spec.unpack(np.asarray(params, np.float32))
    m["Wo"] = np.round(P["Wo"], 3).tolist()
    if spec.name.startswith("pyr"):
        m["mask"] = spec.mask.tolist()
        m["cb"] = np.round(P["cb"], 3).tolist()
        m["Wa"] = np.round(P["Wa"], 3).tolist()
    return m


def export(runs="runs", results="results", out="viewer/index.html", T=500, seed=4242):
    champs = champions(runs)
    archs = [a for a in ORDER if a in champs]
    data = dict(
        consts=dict(WSIZE=WSIZE, CELL=CELL, N_RAYS=N_RAYS, RAY_CH=RAY_CH, FOV=FOV, VIS=VIS, DE=DE,
                    D_IN=D_IN, N_LOCAL=N_LOCAL, N_TASTE=N_TASTE, TB_BAND=TB_BAND, COINC_TH=COINC_TH, TURN_MAX=TURN_MAX, T=T),
        archs=[], scenarios=[], episodes={}, results=None, training={})
    for a in archs:
        spec = build_spec(a)
        data["archs"].append(dict(arch_meta(spec, champs[a][1]), val=champs[a][0],
                                  run=os.path.basename(champs[a][2])))
    for si, scen in enumerate(SHOWCASE):
        W = make_worlds(seed + si, 8, scen)
        e = 0
        if scen == "train":
            e = int(np.argmax(W["wp"][:, W_FLIP0] >= 0))
        wp = W["wp"][e]
        nf = int(wp[0])
        tb = W["tbase"][e]
        data["scenarios"].append(dict(
            id=scen, label=SCENARIO_LABELS[scen],
            hgt=grid8(W["hgt"][e]), tbase=grid8(tb), fric=grid8(W["fric"][e], 0.0, 1.0),
            occ=grid8(W["occ"][e].astype(np.float32), 0.0, 1.0),
            clim=dict(toff=float(wp[W_TOFF]), samp=float(wp[W_SAMP]), sper=float(wp[W_SPER]),
                      sph=float(wp[W_SPH]), icet=float(wp[W_ICET]), icemag=float(wp[W_ICEMAG])),
            type_vis=W["type_vis"][e].tolist(), type_val=W["type_val"][e].tolist()))
        for a in archs:
            spec = build_spec(a)
            tr = trace_episode(champs[a][1], spec, W, e, T)
            ag = tr["agent"]
            n = len(ag)
            nneu = (2 * spec.dims[2]) if a in ("mlp", "mlp_small", "gru") else (3 * spec.dims[2]) if a == "mlp_hebb" else (
                spec.dims[3] * spec.dims[4] * 2 + spec.dims[3] * 4)
            st = tr["stats"]
            data["episodes"][f"{scen}|{a}"] = dict(
                n=n, agent=q8(ag), x=q8(tr["x"]), neu=q8(tr["neu"][:, :nneu]),
                food=food_segments(tr["food"], nf, W["food_type"][e]),
                eats=eat_events(tr["food"], ag, nf, W["food_type"][e], W["type_val"][e]),
                summary=dict(alive=int(st[0]), gain=round(float(st[1]), 3), nut=int(st[2]),
                             tox=int(st[3]), dist=round(float(st[9]), 1)))
            print(f"traced {scen:18s} {a:9s} alive {n}")
    ev_path = os.path.join(results, "eval.json")
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path))
        keep = ["arch", "seed", "scenario", "fitness", "survival_full", "survival_mid",
                "toxic_ratio", "mistake_reduction", "adapt_curve", "meal_curve", "learning_gain", "survival_curve",
                "energy_gained", "dmg_tox", "dmg_temp", "dmg_starve", "n_params"]
        data["results"] = dict(T=ev["T"], n_worlds=ev["n_worlds"], scenarios=ev["scenarios"],
                               scenario_labels=SCENARIO_LABELS,
                               rows=[{k: r[k] for k in keep} for r in ev["rows"]])
    for a in archs:
        curves = []
        for f in sorted(glob.glob(os.path.join(runs, f"{a}_s*", "history.json"))):
            h = json.load(open(f))["history"]
            curves.append([[r["gen"], round(r["val"], 4)] for r in h if "val" in r])
        data["training"][a] = curves
    html = open(TEMPLATE, encoding="utf-8").read().replace(
        "/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="viewer/index.html")
    a = ap.parse_args()
    export(a.runs, a.results, a.out)


if __name__ == "__main__":
    main()
