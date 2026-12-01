"""Run the jobs in queue.yaml one after another. Start it detached so it survives the shell.

Start (detached):
    Start-Process -FilePath uv -ArgumentList 'run','python','scripts/run_queue.py' -WindowStyle Hidden `
      -RedirectStandardOutput data/queue.log -RedirectStandardError data/queue.err.log

Stop: create a file named queue.stop in the repo root. The queue finishes the current job, then exits.

Behaviour:
    - queue.yaml is read before every job, so jobs can be added while the queue runs.
    - A job is ready when it is not done, has not failed, and all its depends_on jobs are done.
      Jobs run in file order. A job whose dependency failed is marked blocked.
    - A job that exits without writing experiments/<exp_id>/DONE is retried once. run_experiment.py resumes
      from the last checkpoint. A job that fails twice is marked failed, and the queue moves on.
    - When no job is ready, the queue waits 5 minutes and checks again.
    - Status goes to data/queue_status.md. Attempts and failures are kept in data/queue_state.json, so a
      restart does not repeat failed jobs. To retry a failed job, delete its entry from that file.
    - Windows is asked to stay awake while the queue runs (SetThreadExecutionState). No global setting changes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
QUEUE_NAME = os.environ.get("MOTIONCB_QUEUE", "queue.yaml")
TAG = "" if QUEUE_NAME == "queue.yaml" else "_" + Path(QUEUE_NAME).stem
QUEUE_FILE = REPO_ROOT / QUEUE_NAME
STATUS_FILE = REPO_ROOT / "data" / f"queue_status{TAG}.md"
STATE_FILE = REPO_ROOT / "data" / f"queue_state{TAG}.json"
STOP_FILE = REPO_ROOT / f"queue{TAG}.stop"
LOG_DIR = REPO_ROOT / "data" / "logs"
POLL_SECONDS = 300
MAX_ATTEMPTS = 2
JOB_TYPES = ("experiment", "hook")
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_queue(path: Path = QUEUE_FILE) -> list[dict[str, Any]]:
    """Jobs in file order. Each job has exp_id, overrides (list), tier, and depends_on (list)."""
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    jobs = []
    for raw in data.get("jobs") or []:
        exp_id = str(raw["exp_id"])
        job_type = str(raw.get("type", "experiment"))
        if job_type not in JOB_TYPES:
            raise ValueError(f"job {exp_id}: unknown type {job_type!r}; choose from {JOB_TYPES}")
        jobs.append(
            {
                "exp_id": exp_id,
                "type": job_type,
                "overrides": [str(o) for o in (raw.get("overrides") or [])],
                "command": [str(c) for c in (raw.get("command") or [])],
                "tier": str(raw.get("tier", "")),
                "depends_on": [str(d) for d in (raw.get("depends_on") or [])],
            }
        )
    return jobs


def load_state(path: Path = STATE_FILE) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict[str, dict[str, Any]], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def status_of(job: dict[str, Any], state: dict[str, dict[str, Any]], is_done: Callable[[str], bool]) -> str:
    """One of done, failed, blocked, ready, waiting."""
    exp_id = job["exp_id"]
    if is_done(exp_id):
        return "done"
    if state.get(exp_id, {}).get("status") == "failed":
        return "failed"
    for dep in job["depends_on"]:
        dep_status = status_of_dependency(dep, state, is_done)
        if dep_status in ("failed", "blocked"):
            return "blocked"
    if all(is_done(dep) for dep in job["depends_on"]):
        return "ready"
    return "waiting"


def status_of_dependency(exp_id: str, state: dict[str, dict[str, Any]], is_done: Callable[[str], bool]) -> str:
    if is_done(exp_id):
        return "done"
    if state.get(exp_id, {}).get("status") == "failed":
        return "failed"
    return "pending"


def next_job(
    jobs: list[dict[str, Any]],
    state: dict[str, dict[str, Any]],
    is_done: Callable[[str], bool],
) -> dict[str, Any] | None:
    """The first job in file order whose status is ready, or None."""
    for job in jobs:
        if status_of(job, state, is_done) == "ready":
            return job
    return None


def run_attempts(job: dict[str, Any], runner: Callable[[dict[str, Any]], int], is_done: Callable[[str], bool],
                 attempts: int = MAX_ATTEMPTS) -> tuple[bool, int]:
    """Run a job up to `attempts` times. Success means the job is done after a run. Returns (ok, attempts used)."""
    used = 0
    for _ in range(attempts):
        used += 1
        runner(job)
        if is_done(job["exp_id"]):
            return True, used
    return False, used


def run_hook_job(job: dict[str, Any]) -> int:
    """Run a hook job: a plain script (for example scripts/decide_recipe.py) with its own log.

    The hook is done when its command exits 0. The runner then writes experiments/<exp_id>/DONE, so the same
    done check works for hooks and experiments.
    """
    if not job["command"]:
        raise ValueError(f"hook job {job['exp_id']} has no command")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{job['exp_id']}.log"
    command = ["uv", "run", "python", *job["command"]]
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {now()} hook start: {' '.join(command)}\n")
        fh.flush()
        completed = subprocess.run(command, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
        fh.write(f"=== {now()} hook exit code {completed.returncode}\n")
    if completed.returncode == 0:
        done_dir = REPO_ROOT / "experiments" / job["exp_id"]
        done_dir.mkdir(parents=True, exist_ok=True)
        (done_dir / "DONE").write_text(f"hook finished {now()}\n", encoding="utf-8")
    return completed.returncode


def runner_for(job: dict[str, Any]) -> Callable[[dict[str, Any]], int]:
    """Hook jobs run their command. Experiment jobs run scripts/run_experiment.py."""
    return run_hook_job if job.get("type", "experiment") == "hook" else run_experiment_job


def run_experiment_job(job: dict[str, Any]) -> int:
    """Run one job in its own process, so a crash or GPU error cannot stop the queue."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{job['exp_id']}.log"
    command = ["uv", "run", "python", "scripts/run_experiment.py", job["exp_id"], *job["overrides"]]
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {now()} start: {' '.join(command)}\n")
        fh.flush()
        completed = subprocess.run(command, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
        fh.write(f"=== {now()} exit code {completed.returncode}\n")
    return completed.returncode


def write_status(jobs: list[dict[str, Any]], state: dict[str, dict[str, Any]],
                 is_done: Callable[[str], bool], note: str, running: str | None = None) -> None:
    lines = [
        "# Queue status",
        "",
        f"Updated {now()}. {note}",
        "",
        "| exp_id | tier | status | attempts | updated |",
        "|---|---|---|---|---|",
    ]
    for job in jobs:
        entry = state.get(job["exp_id"], {})
        status = "running" if job["exp_id"] == running else status_of(job, state, is_done)
        lines.append(f"| {job['exp_id']} | {job['tier']} | {status} | {entry.get('attempts', 0)} | "
                     f"{entry.get('updated', '')} |")
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def keep_awake() -> None:
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def is_done_file(exp_id: str) -> bool:
    return (REPO_ROOT / "experiments" / exp_id / "DONE").exists()


def main() -> int:
    keep_awake()
    state = load_state()
    while True:
        if STOP_FILE.exists():
            jobs = load_queue()
            write_status(jobs, state, is_done_file, "Stopped by queue.stop.")
            print("queue.stop found, exiting", flush=True)
            return 0
        jobs = load_queue()
        job = next_job(jobs, state, is_done_file)
        if job is None:
            write_status(jobs, state, is_done_file, "No ready job. Checking again in 5 minutes.")
            print(f"{now()} no ready job, sleeping {POLL_SECONDS} s", flush=True)
            time.sleep(POLL_SECONDS)
            continue

        exp_id = job["exp_id"]
        print(f"{now()} start {exp_id} ({job['tier']})", flush=True)
        write_status(jobs, state, is_done_file, f"Running {exp_id}.", running=exp_id)
        ok, used = run_attempts(job, runner_for(job), is_done_file)
        entry = state.get(exp_id, {})
        state[exp_id] = {
            "status": "done" if ok else "failed",
            "attempts": entry.get("attempts", 0) + used,
            "updated": now(),
        }
        save_state(state)
        print(f"{now()} {exp_id} {state[exp_id]['status']} after {used} attempt(s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
