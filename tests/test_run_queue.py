"""Job ordering, dependencies, and retry logic of scripts/run_queue.py (no training, fake runners)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_queue", REPO / "scripts" / "run_queue.py")
assert _spec is not None and _spec.loader is not None
run_queue = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_queue)


def _job(exp_id: str, depends_on: list[str] | None = None) -> dict:
    return {"exp_id": exp_id, "overrides": [], "tier": "MUST", "depends_on": depends_on or []}


def test_first_ready_job_in_file_order_and_dependencies() -> None:
    jobs = [_job("A"), _job("B", ["A"]), _job("C")]
    done: set[str] = set()
    is_done = done.__contains__
    assert run_queue.next_job(jobs, {}, is_done)["exp_id"] == "A"
    done.add("A")
    assert run_queue.next_job(jobs, {}, is_done)["exp_id"] == "B"
    done.add("B")
    assert run_queue.next_job(jobs, {}, is_done)["exp_id"] == "C"


def test_failed_dependency_blocks_dependent_and_queue_moves_on() -> None:
    jobs = [_job("A"), _job("B", ["A"]), _job("C")]
    state = {"A": {"status": "failed", "attempts": 2}}
    is_done = set().__contains__
    assert run_queue.status_of(jobs[1], state, is_done) == "blocked"
    assert run_queue.next_job(jobs, state, is_done)["exp_id"] == "C"


def test_retry_once_then_failed() -> None:
    calls: list[str] = []

    def runner(job: dict) -> int:
        calls.append(job["exp_id"])
        return 1

    ok, used = run_queue.run_attempts(_job("X"), runner, set().__contains__)
    assert (ok, used) == (False, 2)
    assert calls == ["X", "X"]


def test_resume_on_second_attempt_counts_as_done() -> None:
    finished: set[str] = set()
    attempts: list[int] = []

    def runner(job: dict) -> int:
        attempts.append(1)
        if len(attempts) == 2:  # the second attempt resumes and finishes the job
            finished.add(job["exp_id"])
        return 0 if len(attempts) == 2 else 1

    ok, used = run_queue.run_attempts(_job("Y"), runner, finished.__contains__)
    assert (ok, used) == (True, 2)


def test_load_queue_reads_fields_in_order(tmp_path: Path) -> None:
    path = tmp_path / "queue.yaml"
    path.write_text(
        "jobs:\n"
        "  - exp_id: p2_rgb_s42\n"
        "    overrides: [seed=42]\n"
        "    tier: MUST\n"
        "  - exp_id: p2_nrg_s42\n"
        "    depends_on: [p2_rgb_s42]\n",
        encoding="utf-8",
    )
    jobs = run_queue.load_queue(path)
    assert [j["exp_id"] for j in jobs] == ["p2_rgb_s42", "p2_nrg_s42"]
    assert jobs[0]["overrides"] == ["seed=42"]
    assert jobs[1]["depends_on"] == ["p2_rgb_s42"]
    assert jobs[1]["overrides"] == []
