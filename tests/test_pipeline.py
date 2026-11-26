"""End-to-end smoke test for evolve -> evaluate -> report -> export."""
import json

from pneuro.evaluate import evaluate
from pneuro.evolve import evolve
from pneuro.export import export
from pneuro.report import report


def test_e2e_pipeline_smoke(tmp_path):
    runs = str(tmp_path / "runs")
    results = str(tmp_path / "results")
    viewer = str(tmp_path / "viewer" / "index.html")

    for arch in ("mlp", "pyr_hebb"):
        evolve(arch, gens=2, pop=6, n_worlds=2, T=40, seed=0, val_every=1, n_val=2,
               out=runs, log=lambda *_: None)

    rows = evaluate(runs=runs, out=results, n_worlds=2, T=40, log=lambda *_: None)
    assert len(rows) > 0

    ev = json.load(open(tmp_path / "results" / "eval.json"))
    assert "provenance" in ev
    assert len(ev["provenance"]["constants_sha256"]) == 64
    assert len(ev["lesion_rows"]) > 0

    report(runs=runs, results=results)
    report_md = (tmp_path / "results" / "report.md").read_text()
    assert "> Provenance:" in report_md
    for png in ("training_curves.png", "ood_fitness.png", "ood_survival.png", "learning.png"):
        assert (tmp_path / "results" / png).stat().st_size > 0

    export(runs=runs, results=results, out=viewer, T=40, seed=7)
    assert (tmp_path / "viewer" / "index.html").stat().st_size > 1000
