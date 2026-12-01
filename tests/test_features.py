import sys
from pathlib import Path

import pytest

import src.embodied as E
import src.features as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import command, expand  # noqa: E402
from runio import read_run, run_paths, write_run  # noqa: E402


def test_default_variants_are_the_engine_defaults():
    assert F.detect() == {n: f["default"] for n, f in F.FEATURES.items()}
    assert all(getattr(E, k) == v for k, v in F.resolve({}).items())


@pytest.mark.parametrize("choice", [{"hormone": "gland"}, {"hormones": "meal"}])
def test_unknown_feature_or_variant_is_rejected(choice):
    with pytest.raises(ValueError):
        F.resolve(choice)


@pytest.mark.parametrize("name,var", [(n, v) for n, f in F.FEATURES.items() for v in f["variants"]])
def test_every_variant_runs_and_is_detected(monkeypatch, name, var):
    for k, v in F.resolve({name: var}).items():
        monkeypatch.setattr(E, k, v)
    assert F.detect()[name] == var
    w = E.EmbodiedWorld(seed=0, n_init=12)
    for _ in range(5):
        w.step()
    assert w.tick == 5


def test_experiment_expands_axes_by_conditions():
    cfg = dict(out="r", ticks=100, snap=50, seeds=[0, 2],
               base={"food": "patch", "set": ["N_FOOD=900"]},
               axes={"hormone": ["off", "meal"]},
               conditions={"solo": {}, "pred": {"contact": "on", "predation": "on",
                                                 "switch_at": [[60, "PREDATION=0"]]}})
    jobs = expand(cfg)
    assert len(jobs) == 2 * 2 * 2
    j = next(j for j in jobs if j["dir"] == str(Path("r", "meal", "pred")) and j["seed"] == 2)
    assert j["features"] == {"food": "patch", "hormone": "meal", "contact": "on", "predation": "on"}
    assert j["set"] == ["N_FOOD=900"] and j["switch_at"] == [[60, "PREDATION=0"]]
    cmd = command(j)
    assert "--feature" in cmd and "hormone=meal" in cmd and cmd[cmd.index("--switch-at") + 1] == "60"
    with pytest.raises(ValueError):
        expand(dict(cfg, axes={"hormone": ["gland"]}))


def test_run_files_round_trip_compressed_and_plain(tmp_path):
    write_run(tmp_path / "seed3.json.xz", {"meta": {"seed": 3}})
    (tmp_path / "seed1.json").write_text('{"meta": {"seed": 1}}')
    (tmp_path / "seed1.json.xz").write_bytes(b"not read: the plain file wins")
    paths = run_paths(tmp_path)
    assert list(paths) == [1, 3]
    assert [read_run(p)["meta"]["seed"] for p in paths.values()] == [1, 3]
