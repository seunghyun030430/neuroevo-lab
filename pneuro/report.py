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

ORDER = ["pyr_hebb", "mlp", "pyr", "gru", "pyr_add", "mlp_hebb"]
# categorical slots 1..6 of the validated reference palette (light mode), fixed order
COLORS = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
FACTORIAL = [("mlp", "Point", "fixed"), ("mlp_hebb", "Point", "Hebbian"),
             ("pyr", "Pyramidal", "fixed"), ("pyr_hebb", "Pyramidal", "Hebbian")]
NON_OOD = ("train", "reversed_start")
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


def adapt_curves(table, out, scen=("reversed_start", "ood_frequent_flip", "ood_novel_mapping")):
    fig, axes = plt.subplots(1, len(scen), figsize=(11, 3.6), dpi=150, sharey=True)
    for ax, s in zip(axes, scen):
        _style(ax)
        for a in ORDER:
            if a not in table:
                continue
            curves = np.array(table[a][s]["adapt_curve"], float)
            m = np.nanmean(curves, 0)
            xs = (np.arange(len(m)) + 0.5) * SINCE_W
            ax.plot(xs, m, color=COLORS[a], lw=2, marker="o", ms=4, label=LABELS[a])
        ax.set_title(SCENARIO_LABELS[s], color=INK, loc="left", fontsize=10)
        ax.set_xlabel("Ticks since value-mapping change", color=INK2, fontsize=9)
    axes[0].set_ylabel("Toxic share of meals", color=INK2)
    axes[0].set_xlabel("Ticks since birth (start against the prior)", color=INK2, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "adaptation.png"))
    plt.close(fig)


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
    adapt_curves(table, results)

    archs = [a for a in ORDER if a in table]
    L = ["# Results\n", f"Champions evaluated on {ev['n_worlds']} unseen worlds per scenario, "
         f"T = {ev['T']} ticks. Mean ± s.e. across seeds.\n",
         "![training](training_curves.png)\n", "![fitness](ood_fitness.png)\n",
         "![survival](ood_survival.png)\n", "![adaptation](adaptation.png)\n"]
    for metric, title in [("fitness", "Fitness"), ("survival_full", "Survival rate"),
                          ("survival_mid", "Survival at T/2 (initial)"),
                          ("toxic_ratio", "Toxic share of meals (lower is better)"),
                          ("mistake_reduction", "Within-episode mistake reduction (higher is better)")]:
        L.append(f"\n## {title}\n")
        L.append("| Architecture | Params | " + " | ".join(SCENARIO_LABELS[s] for s in scen) + " |")
        L.append("|---|---:|" + "---:|" * len(scen))
        for a in archs:
            cells = []
            for s in scen:
                m, se = _agg(table[a][s][metric])
                cells.append("–" if np.isnan(m) else f"{m:.3f} ± {se:.3f}")
            L.append(f"| {LABELS[a]} | {nparams[a]} | " + " | ".join(cells) + " |")
    L.append("\n## Parameter efficiency (mean OOD fitness per 1k params)\n")
    L.append("| Architecture | Params | Mean OOD fitness | Fitness / kparam |")
    L.append("|---|---:|---:|---:|")
    for a in archs:
        ood = [np.mean(table[a][s]["fitness"]) for s in scen if s not in NON_OOD]
        L.append(f"| {LABELS[a]} | {nparams[a]} | {np.mean(ood):.3f} | {np.mean(ood) / (nparams[a] / 1000):.3f} |")
    if all(a in table for a, _, _ in FACTORIAL):
        L.append("\n## 2×2: neuron model × plasticity\n")
        L.append("Reversed start = born against the prior mapping, no reversal: the clean probe of "
                 "within-lifetime learning. Mistake reduction = 1 − (toxic share after 75 ticks) / "
                 "(toxic share in the first 50 ticks).\n")
        L.append("| Neuron | Plasticity | Params | Reversed start: toxic share 0–50 → 75+ | "
                 "Mistake reduction | Frequent reversals: mistake reduction | In-dist. fitness | Mean OOD fitness |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for a, neuron, plast in FACTORIAL:
            e = _agg(table[a]["reversed_start"]["mistake_early"])[0]
            l = _agg(table[a]["reversed_start"]["mistake_late"])[0]
            mr, mse = _agg(table[a]["reversed_start"]["mistake_reduction"])
            fr, fse = _agg(table[a]["ood_frequent_flip"]["mistake_reduction"])
            fi, fise = _agg(table[a]["train"]["fitness"])
            ood = np.mean([np.mean(table[a][s]["fitness"]) for s in scen if s not in NON_OOD])
            L.append(f"| {neuron} | {plast} | {nparams[a]} | {e:.2f} → {l:.2f} | {mr:+.2f} ± {mse:.2f} | "
                     f"{fr:+.2f} ± {fse:.2f} | {fi:.3f} ± {fise:.3f} | {ood:.3f} |")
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
