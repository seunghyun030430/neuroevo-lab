"""Run files of scripts/embodied_multiseed.py: seed<N>.json.xz (xz-compressed JSON) or plain seed<N>.json."""
import json
import lzma
from pathlib import Path


def run_paths(d):
    """{seed: path} of the run files in directory d, sorted by seed (plain .json wins if both exist)."""
    out = {}
    for p in Path(d).glob("seed*.json*"):
        if p.name.endswith(".json.xz"):
            stem = p.name[:-8]
        elif p.name.endswith(".json"):
            stem = p.name[:-5]
        else:
            continue
        if not stem[4:].isdigit():
            continue
        s = int(stem[4:])
        if s not in out or p.suffix == ".json":
            out[s] = p
    return dict(sorted(out.items()))


def read_run(p):
    p = Path(p)
    with (lzma.open(p, "rt") if p.suffix == ".xz" else open(p)) as f:
        return json.load(f)


def write_run(p, data):
    """Write data as xz-compressed JSON (about 1/7 of the plain size)."""
    with lzma.open(p, "wt", preset=6) as f:
        json.dump(data, f, separators=(",", ":"))
