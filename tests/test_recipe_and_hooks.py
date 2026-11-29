"""Recipe decision (F6), recipe file, hook jobs in the queue runner, and the smoke chip limit (synthetic data only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data.experiment_data import build_exp_dataset
from src.data.recipes import BASELINE, read_recipe_file, recipe_info, write_recipe_file

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


decide_recipe = _load("decide_recipe", "scripts/decide_recipe.py")
run_queue = _load("run_queue", "scripts/run_queue.py")


def _run(exp_id: str, recipe: str, seed: int, val: float, test: float = 0.5) -> dict[str, Any]:
    return {"exp_id": exp_id, "recipe": recipe, "seed": seed, "val_f1": val, "test_f1": test}


RGB_RUNS = [
    _run("p2_rgb_s42", "RGB", 42, 0.6560),
    _run("p2_rgb_s43", "RGB", 43, 0.6602),
    _run("p2_rgb_s44", "RGB", 44, 0.6522),
]


def test_rgb_wins_when_no_candidate_beats_noise_band() -> None:
    decision = decide_recipe.decide(RGB_RUNS + [_run("p2_nrg_s42", "NRG", 42, 0.6299)])
    assert decision["recipe"] == BASELINE
    assert decision["candidates"][0]["better_than_rgb"] is False
    assert decision["noise_band"] == pytest.approx(0.015)


def test_candidate_above_noise_band_wins_on_validation() -> None:
    runs = RGB_RUNS + [_run("p2_nrg_s42", "NRG", 42, 0.6800)]
    decision = decide_recipe.decide(runs)
    assert decision["recipe"] == "NRG"
    assert decision["channels"] == 3
    assert decision["images_dir"] == "data/yolo_nrg"


def test_best_validation_candidate_wins_not_best_test() -> None:
    runs = RGB_RUNS + [
        _run("p2_nrg_s42", "NRG", 42, 0.6800, test=0.90),
        _run("p2_rgbn_s42", "RGBN", 42, 0.6900, test=0.10),
    ]
    decision = decide_recipe.decide(runs)
    assert decision["recipe"] == "RGBN"
    assert decision["channels"] == 4


def test_candidate_inside_noise_band_does_not_win() -> None:
    # RGB spread is about 0.004 (sample std), so the band is the 0.015 floor. A gain of 0.010 is not enough.
    decision = decide_recipe.decide(RGB_RUNS + [_run("p2_nrg_s42", "NRG", 42, 0.6661)])
    assert decision["recipe"] == BASELINE


def test_noise_band_uses_twice_the_rgb_std_when_larger_than_floor() -> None:
    wide = [_run("p2_rgb_s42", "RGB", 42, 0.60), _run("p2_rgb_s43", "RGB", 43, 0.66), _run("p2_rgb_s44", "RGB", 44, 0.63)]
    decision = decide_recipe.decide(wide)
    assert decision["noise_band"] > 0.015
    assert decision["noise_band"] == pytest.approx(2 * decision["baseline"]["val_f1_sample_std"], abs=1e-6)


def test_decision_needs_a_baseline() -> None:
    with pytest.raises(ValueError, match="baseline"):
        decide_recipe.decide([_run("p2_nrg_s42", "NRG", 42, 0.7)])


def test_recipe_file_round_trip(tmp_path: Path) -> None:
    decision = decide_recipe.decide(RGB_RUNS)
    path = tmp_path / "recipe.yaml"
    write_recipe_file(decision, path)
    loaded = read_recipe_file(path)
    assert loaded["recipe"] == "RGB"
    assert loaded["images_dir"] == "data/yolo_p1"


def test_missing_recipe_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="decide_recipe"):
        read_recipe_file(tmp_path / "missing.yaml")


def test_unknown_recipe_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown recipe"):
        recipe_info("HSV")


def test_load_queue_reads_hook_jobs(tmp_path: Path) -> None:
    queue = tmp_path / "queue.yaml"
    queue.write_text(
        "jobs:\n"
        "  - exp_id: hook_x\n"
        "    type: hook\n"
        "    command: [scripts/decide_recipe.py]\n"
        "    depends_on: [p2_nrg_s42]\n"
        "  - exp_id: p3_y_s42\n"
        "    overrides: [recipe=auto]\n",
        encoding="utf-8",
    )
    hook, experiment = run_queue.load_queue(queue)
    assert hook["type"] == "hook"
    assert hook["command"] == ["scripts/decide_recipe.py"]
    assert experiment["type"] == "experiment"
    assert experiment["overrides"] == ["recipe=auto"]


def test_load_queue_rejects_unknown_type(tmp_path: Path) -> None:
    queue = tmp_path / "queue.yaml"
    queue.write_text("jobs:\n  - exp_id: a\n    type: shell\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown type"):
        run_queue.load_queue(queue)


def test_runner_for_dispatches_by_type() -> None:
    assert run_queue.runner_for({"type": "hook"}) is run_queue.run_hook_job
    assert run_queue.runner_for({"type": "experiment"}) is run_queue.run_experiment_job
    assert run_queue.runner_for({"exp_id": "old_job"}) is run_queue.run_experiment_job


def test_hook_writes_done_only_on_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_queue, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_queue, "LOG_DIR", tmp_path / "logs")
    commands: list[list[str]] = []

    class Result:
        returncode = 0

    def fake_run(command: list[str], **_: Any) -> Result:
        commands.append(command)
        return Result()

    monkeypatch.setattr(run_queue.subprocess, "run", fake_run)
    job = {"exp_id": "hook_t", "type": "hook", "command": ["scripts/decide_recipe.py"], "overrides": [], "depends_on": []}
    assert run_queue.run_hook_job(job) == 0
    assert commands == [["uv", "run", "python", "scripts/decide_recipe.py"]]
    assert (tmp_path / "experiments" / "hook_t" / "DONE").exists()

    Result.returncode = 1
    failing = dict(job, exp_id="hook_fail")
    assert run_queue.run_hook_job(failing) == 1
    assert not (tmp_path / "experiments" / "hook_fail" / "DONE").exists()


def _write_source(source: Path, split: str, stem: str) -> None:
    (source / "images" / split).mkdir(parents=True, exist_ok=True)
    (source / "labels" / split).mkdir(parents=True, exist_ok=True)
    (source / "images" / split / f"{stem}.png").write_bytes(b"png")
    (source / "labels" / split / f"{stem}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")


def test_smoke_limit_keeps_few_chips_in_every_list(tmp_path: Path) -> None:
    source = tmp_path / "source"
    specs = []
    for split, count in (("train", 20), ("val", 12), ("test", 12)):
        for n in range(count):
            stem = f"{split}_{n}"
            _write_source(source, split, stem)
            specs.append((stem, split, "positive" if n % 2 == 0 else "negative"))
    table = pd.DataFrame({"chip_id": [s[0] for s in specs], "split": [s[1] for s in specs]})
    index = pd.DataFrame({"chip_id": table["chip_id"], "kind": [s[2] for s in specs], "split": table["split"]})

    counts = build_exp_dataset(
        tmp_path / "exp", table, index, source, val_subset_size=2500, seed=42, limit=4
    )
    assert counts == {"train": 4, "val": 4, "full_val": 4, "test": 4}
    assert len((tmp_path / "exp" / "train.txt").read_text(encoding="utf-8").split()) == 4


def test_no_smoke_limit_keeps_all_chips(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_source(source, "train", "a")
    _write_source(source, "val", "b")
    _write_source(source, "test", "c")
    table = pd.DataFrame({"chip_id": ["a", "b", "c"], "split": ["train", "val", "test"]})
    index = pd.DataFrame({"chip_id": ["a", "b", "c"], "kind": ["positive"] * 3, "split": ["train", "val", "test"]})
    counts = build_exp_dataset(tmp_path / "exp", table, index, source, val_subset_size=2500, seed=42)
    assert counts == {"train": 1, "val": 1, "full_val": 1, "test": 1}
