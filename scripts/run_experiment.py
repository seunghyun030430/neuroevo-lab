"""Run every condition x seed of an experiment file with scripts/embodied_multiseed.py.

An experiment file (experiments/*.toml) names features (src/features.py) per condition:

  out = "results/ecology"        # condition directories go under here
  ticks = 60000
  snap = 2000
  seeds = 10                     # seeds 0..9, or a list such as [0, 3, 7]

  [base]                         # features (and raw constants) shared by all conditions
  food = "patch"
  set = ["FOOD_PATCH_SD=6.0"]    # optional raw constants, applied after the features

  [axes]                         # optional: every combination is a condition, out/<v1>/<v2>/...
  hormone = ["off", "meal"]

  [conditions.contact]           # optional: named conditions, out/[<axes>/]<name>
  contact = "on"
  switch_at = [[50001, "CONTACT=0"]]   # optional acute switches

Runs whose seed file already exists are skipped, so a stopped or extended experiment resumes.
Each run logs to <dir>/seed<N>.log.

Usage: uv run python scripts/run_experiment.py experiments/ecology.toml [-j 6] [--dry-run]
"""
import argparse
import itertools
import os
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import src.features as F  # noqa: E402
from runio import run_paths  # noqa: E402

RUN = ROOT / "scripts" / "embodied_multiseed.py"


def _split(table):
    t = dict(table)
    return t.pop("set", []), t.pop("switch_at", []), t


def expand(cfg):
    """Jobs (one per condition x seed) of an experiment config dict."""
    base_set, base_sw, base = _split(cfg.get("base", {}))
    axes = cfg.get("axes", {})
    names = list(axes)
    combos = list(itertools.product(*(axes[n] for n in names)))
    conds = cfg.get("conditions") or {"": {}}
    seeds = cfg.get("seeds", 10)
    seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    jobs = []
    for combo in combos:
        for cname, table in conds.items():
            c_set, c_sw, c_feat = _split(table)
            feats = {**base, **dict(zip(names, combo)), **c_feat}
            F.resolve(feats)                                  # unknown feature / variant -> ValueError
            d = Path(cfg["out"], *combo, *([cname] if cname else []))
            for s in seeds:
                jobs.append(dict(dir=str(d), seed=s, ticks=cfg["ticks"], snap=cfg.get("snap", 1000),
                                 features=feats, set=base_set + c_set,
                                 switch_at=[[int(t), str(kv)] for t, kv in base_sw + c_sw]))
    return jobs


def command(job):
    cmd = [sys.executable, str(RUN), "--seed", str(job["seed"]), "--ticks", str(job["ticks"]),
           "--snap", str(job["snap"]), "--out", job["dir"]]
    for k, v in job["features"].items():
        cmd += ["--feature", f"{k}={v}"]
    for kv in job["set"]:
        cmd += ["--set", kv]
    for t, kv in job["switch_at"]:
        cmd += ["--switch-at", str(t), kv]
    return cmd


def _perf_cores():
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return max(1, (os.cpu_count() or 2) // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("-j", "--jobs", type=int, default=_perf_cores())
    ap.add_argument("--dry-run", action="store_true", help="print the commands of the missing runs")
    a = ap.parse_args()
    with open(a.config, "rb") as f:
        cfg = tomllib.load(f)
    try:
        jobs = expand(cfg)
    except ValueError as e:
        raise SystemExit(f"{a.config}: {e}")
    todo = [j for j in jobs if j["seed"] not in run_paths(j["dir"])]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run with {a.jobs} workers", flush=True)
    if a.dry_run:
        for j in todo:
            print(" ".join(command(j)))
        return

    def one(job):
        Path(job["dir"]).mkdir(parents=True, exist_ok=True)
        with open(Path(job["dir"]) / f"seed{job['seed']}.log", "w") as log:
            return subprocess.run(command(job), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode

    failed = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            j, rc = futs[fut], fut.result()
            failed += rc != 0
            print(f"[{k}/{len(todo)}] {j['dir']} seed {j['seed']} " + ("ok" if rc == 0 else f"FAILED ({rc})"), flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; see their seed<N>.log")


if __name__ == "__main__":
    main()
