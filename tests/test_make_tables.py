"""Summary table verdicts and noise band (runbook F5), from synthetic result dictionaries."""

from __future__ import annotations

import importlib.util
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_tables", REPO / "scripts" / "make_tables.py")
assert _spec is not None and _spec.loader is not None
make_tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_tables)


def _run(group: str, seed: int, val: float, test: float) -> dict:
    return {"group": group, "seed": seed, "phase": "p2",
            "val_full": {"f1_iou05": val}, "test": {"f1_iou05": test}}


def test_noise_band_from_baseline_seeds_and_verdicts() -> None:
    base_vals = [0.600, 0.610, 0.590]
    results = [_run("p2_rgb", s, v, 0.55) for s, v in zip((42, 43, 44), base_vals)]
    results += [_run("p2_nrg", 42, 0.640, 0.56)]   # clearly above the noise band
    results += [_run("p2_same", 42, 0.601, 0.55)]  # inside the band

    rows = {r["group"]: r for r in make_tables.build_rows(results, "p2_rgb")}
    expected_noise = max(0.015, 2 * statistics.stdev(base_vals))
    assert abs(rows["p2_rgb"]["noise_band"] - round(expected_noise, 4)) < 1e-9
    assert rows["p2_rgb"]["verdict"] == "baseline"
    assert rows["p2_nrg"]["verdict"] == "better"
    assert rows["p2_same"]["verdict"] == "no detectable difference"


def test_single_seed_baseline_uses_noise_floor() -> None:
    results = [_run("p2_rgb", 42, 0.600, 0.55), _run("p2_x", 42, 0.590, 0.55)]
    rows = {r["group"]: r for r in make_tables.build_rows(results, "p2_rgb")}
    assert rows["p2_rgb"]["noise_band"] == 0.015
    assert rows["p2_x"]["verdict"] == "no detectable difference"
    assert rows["p2_x"]["val_f1_std"] == "n/a"


def test_group_name_strips_seed_suffix() -> None:
    spec = importlib.util.spec_from_file_location("run_experiment", REPO / "scripts" / "run_experiment.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.group_name("p2_rgb_s43") == "p2_rgb"
    assert module.group_name("p2_smoke") == "p2_smoke"
