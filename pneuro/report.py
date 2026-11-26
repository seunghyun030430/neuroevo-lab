"""Static report: training curves, OOD comparison, adaptation curves -> results/*.png + report.md

usage: python -m pneuro.report --runs runs --results results
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import SINCE_W  # noqa: E402
from .models import LABELS  # noqa: E402
from .worlds import SCENARIO_LABELS  # noqa: E402

ORDER = ["pyr_hebb", "mlp", "pyr", "gru", "pyr_add", "mlp_hebb", "mlp_small"]
# categorical slots 1..7 of the validated reference palette (light mode), fixed order
COLORS = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
MEAL_BINS = ["1–3", "4–6", "7–10", "11–15", "16+"]
FACTORIAL = [("mlp", "Point", "fixed"), ("mlp_hebb", "Point", "Hebbian"),
             ("pyr", "Pyramidal", "fixed"), ("pyr_hebb", "Pyramidal", "Hebbian")]
NON_OOD = ("train",)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _agg(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def _ratio_late(t):
    """Pooled toxic share from the 7th meal on (meal-order bins 2+), across seeds."""
    c = np.array(t["meal_curve"], float)[:, 2:]
    n = np.array(t["meal_counts"], float)[:, 2:]
    ok = ~np.isnan(c) & (n > 0)
    return float((c[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else float("nan")


def training_curves(runs, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    _style(ax)
    for arch in ORDER:
        hs = []
        for f in sorted(glob.glob(os.path.join(runs, f"{arch}_s*", "history.json"))):
            h = json.load(open(f))["history"]
            hs.append([(r["gen"], r["val"]) for r in h if "val" in r])
        if not hs:
            continue
        n = min(len(h) for h in hs)
        g = np.array([p[0] for p in hs[0][:n]])
        v = np.array([[p[1] for p in h[:n]] for h in hs])
        m = v.mean(0)
        ax.plot(g, m, color=COLORS[arch], lw=2, label=LABELS[arch])
        if len(v) > 1:
            se = v.std(0, ddof=1) / np.sqrt(len(v))
            ax.fill_between(g, m - se, m + se, color=COLORS[arch], alpha=0.15, lw=0)
    ax.set_xlabel("Generation", color=INK2)
    ax.set_ylabel("Validation fitness (CMA mean)", color=INK2)
    ax.set_title("Evolution on the training distribution", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"))
    plt.close(fig)


def grouped_bars(table, scen, metric, ylabel, title, fname, out, ylim=None):
    archs = [a for a in ORDER if a in table]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    _style(ax)
    w = 0.8 / len(archs)
    for i, a in enumerate(archs):
        ms = [_agg(table[a][s][metric]) for s in scen]
        xs = np.arange(len(scen)) + (i - (len(archs) - 1) / 2) * w
        ax.bar(xs, [m[0] for m in ms], w * 0.9, yerr=[m[1] for m in ms], color=COLORS[a],
               label=LABELS[a], error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
    ax.set_xticks(np.arange(len(scen)))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scen], fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=len(archs), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def learning_curves(table, out):
    """Toxic share by meal order (train, novel foods) and by time since a value change."""
    panels = [("train", "meal"), ("ood_novel_foods", "meal"), ("ood_frequent_flip", "since")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=150, sharey=True)
    for ax, (s, kind) in zip(axes, panels):
        _style(ax)
        for a in ORDER:
            if a not in table:
                continue
            key = "meal_curve" if kind == "meal" else "adapt_curve"
            m = np.nanmean(np.array(table[a][s][key], float), 0)
            xs = np.arange(len(m)) if kind == "meal" else (np.arange(len(m)) + 0.5) * SINCE_W
            ax.plot(xs, m, color=COLORS[a], lw=2, marker="o", ms=4, label=LABELS[a])
        ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(SCENARIO_LABELS[s], color=INK, loc="left", fontsize=10)
        if kind == "meal":
            ax.set_xticks(range(len(MEAL_BINS)))
            ax.set_xticklabels(MEAL_BINS, fontsize=8)
            ax.set_xlabel("Meal number in this life", color=INK2, fontsize=9)
        else:
            ax.set_xlabel("Ticks since food values were re-drawn", color=INK2, fontsize=9)
    axes[0].set_ylabel("Toxic share of meals", color=INK2)
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning.png"))
    plt.close(fig)


def _fmt(m, se, signed=False):
    if np.isnan(m):
        return "–"
    return f"{m:+.2f} ± {se:.2f}" if signed else f"{m:.3f} ± {se:.3f}"


def report(runs="runs", results="results"):
    ev = json.load(open(os.path.join(results, "eval.json")))
    scen = ev["scenarios"]
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    nparams = {}
    for r in ev["rows"]:
        nparams[r["arch"]] = r["n_params"]
        for k, v in r.items():
            if isinstance(v, (int, float, list)):
                table[r["arch"]][r["scenario"]][k].append(v)
    training_curves(runs, results)
    grouped_bars(table, scen, "fitness", "Fitness", "Fitness: in-distribution vs OOD extremes",
                 "ood_fitness.png", results)
    grouped_bars(table, scen, "survival_full", "Survival to end of episode",
                 "Zero-shot survival rate", "ood_survival.png", results, (0, 1))
    learning_curves(table, results)
    lesion = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in ev.get("lesion_rows", []):
        for k, v in r.items():
            if isinstance(v, (int, float)):
                lesion[r["arch"]][r["scenario"]][k].append(v)

    archs = [a for a in ORDER if a in table]
    L = ["# Results\n", f"Champions evaluated on {ev['n_worlds']} unseen worlds per scenario, "
         f"T = {ev['T']} ticks. Mean ± s.e. across seeds.\n"]
    prov = ev.get("provenance")
    if prov:
        dirty = " (dirty)" if prov.get("git_dirty") else ""
        pkgs = prov.get("packages", {})
        L.append(
            f"> Provenance: commit `{prov.get('git_commit', 'unknown')}`{dirty} · "
            f"constants `{str(prov.get('constants_sha256', ''))[:12]}` · "
            f"python `{prov.get('python', '')}` · "
            f"numpy `{pkgs.get('numpy', '')}` · numba `{pkgs.get('numba', '')}` · "
            f"{prov.get('timestamp_utc', '')}\n"
        )
    L.extend(["![training](training_curves.png)\n", "![fitness](ood_fitness.png)\n",
              "![survival](ood_survival.png)\n", "![learning](learning.png)\n"])
    for metric, title in [("fitness", "Fitness"), ("survival_full", "Survival rate"),
                          ("survival_mid", "Survival at T/2 (initial)"),
                          ("toxic_ratio", "Toxic share of meals (lower is better)"),
                          ("learning_gain", "In-life learning gain: 1 − toxic share (meal 7+) / (meals 1–3), higher is better"),
                          ("mistake_reduction", "Recovery after a value change: 1 − toxic share (75+ ticks) / (first 50 ticks)")]:
        L.append(f"\n## {title}\n")
        L.append("| Architecture | Params | " + " | ".join(SCENARIO_LABELS[s] for s in scen) + " |")
        L.append("|---|---:|" + "---:|" * len(scen))
        for a in archs:
            cells = []
            for s in scen:
                m, se = _agg(table[a][s][metric])
                cells.append(_fmt(m, se, metric in ("learning_gain", "mistake_reduction")))
            L.append(f"| {LABELS[a]} | {nparams[a]} | " + " | ".join(cells) + " |")
    L.append("\n## Parameter efficiency (mean OOD fitness per 1k params)\n")
    L.append("| Architecture | Params | Mean OOD fitness | Fitness / kparam |")
    L.append("|---|---:|---:|---:|")
    for a in archs:
        ood = [np.mean(table[a][s]["fitness"]) for s in scen if s not in NON_OOD]
        L.append(f"| {LABELS[a]} | {nparams[a]} | {np.mean(ood):.3f} | {np.mean(ood) / (nparams[a] / 1000):.3f} |")
    if all(a in table for a, _, _ in FACTORIAL):
        L.append("\n## 2×2: neuron model × plasticity\n")
        L.append("Food values are re-drawn every life, so a brain that does not learn eats toxic food "
                 "~50% of the time at every meal. A falling toxic share across meals is learning from "
                 "experience within the life.\n")
        L.append("| Neuron | Plasticity | Params | Toxic share: meals 1–3 → 7+ | Learning gain | "
                 "Novel foods: learning gain | In-dist. fitness | Mean OOD fitness |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for a, neuron, plast in FACTORIAL:
            mc = np.nanmean(np.array(table[a]["train"]["meal_curve"], float), 0)
            late = _ratio_late(table[a]["train"])
            lg = _agg(table[a]["train"]["learning_gain"])
            ln = _agg(table[a]["ood_novel_foods"]["learning_gain"])
            ood = np.mean([np.mean(table[a][s]["fitness"]) for s in scen if s not in NON_OOD])
            L.append(f"| {neuron} | {plast} | {nparams[a]} | {mc[0]:.2f} → {late:.2f} | {_fmt(*lg, True)} | "
                     f"{_fmt(*ln, True)} | {_fmt(*_agg(table[a]['train']['fitness']))} | {ood:.3f} |")
    if lesion:
        L.append("\n## Plasticity lesion (alpha = 0 at test, all other weights unchanged)\n")
        L.append("If the evolved brain relies on its Hebbian synapses, removing them should cost fitness "
                 "and learning gain. Δ = lesioned − intact, paired by seed.\n")
        L.append("| Architecture | Scenario | Fitness intact → lesioned | Δ fitness | Learning gain intact → lesioned |")
        L.append("|---|---|---:|---:|---:|")
        for a in ORDER:
            if a not in lesion:
                continue
            for s in lesion[a]:
                fi, fl = table[a][s]["fitness"], lesion[a][s]["fitness"]
                d = _agg([l - i for i, l in zip(fi, fl)])
                gi, gl = _agg(table[a][s]["learning_gain"])[0], _agg(lesion[a][s]["learning_gain"])[0]
                L.append(f"| {LABELS[a]} | {SCENARIO_LABELS[s]} | {np.mean(fi):.3f} → {np.mean(fl):.3f} | "
                         f"{d[0]:+.3f} ± {d[1]:.3f} | {gi:+.2f} → {gl:+.2f} |")
    if "mlp_small" in table and "pyr" in table:
        L.append("\n## Size-matched control\n")
        L.append("| Architecture | Params | In-dist. fitness | Mean OOD fitness | Learning gain |")
        L.append("|---|---:|---:|---:|---:|")
        for a in ("mlp_small", "pyr", "pyr_add", "pyr_hebb", "mlp"):
            if a in table:
                ood = np.mean([np.mean(table[a][s]["fitness"]) for s in scen if s not in NON_OOD])
                L.append(f"| {LABELS[a]} | {nparams[a]} | {_fmt(*_agg(table[a]['train']['fitness']))} | "
                         f"{ood:.3f} | {_fmt(*_agg(table[a]['train']['learning_gain']), True)} |")
    with open(os.path.join(results, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(results, "report.md"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    report(a.runs, a.results)


if __name__ == "__main__":
    main()
