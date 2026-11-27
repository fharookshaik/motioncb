"""Summary table for one phase, from experiments/*/result.json.

Usage:
    uv run python scripts/make_tables.py --phase p2 --baseline p2_rgb

Runs are grouped by their group name (exp_id without the _s<seed> suffix). For each group the table gives the mean
and sample standard deviation over seeds of full-validation and test F1@0.5, and the difference to the baseline.

Noise band (runbook F5): max(0.015, 2 x sample standard deviation of the baseline's full-validation F1@0.5).
Verdict (F5): a group is better if its mean full-validation F1@0.5 exceeds the baseline mean by more than the
noise band, worse if it is lower by more than the band, otherwise no detectable difference.

Writes experiments/summary/<phase>.csv and <phase>.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NOISE_FLOOR = 0.015
COLUMNS = [
    "group", "seeds", "val_f1_mean", "val_f1_std", "test_f1_mean", "test_f1_std",
    "delta_val_vs_baseline", "noise_band", "verdict",
]


def load_results(phase: str, root: Path = REPO_ROOT / "experiments") -> list[dict[str, Any]]:
    results = []
    for path in sorted(root.glob("*/result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("phase") == phase:
            results.append(data)
    return results


def _std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def build_rows(results: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)

    base_runs = groups.get(baseline, [])
    base_val = [r["val_full"]["f1_iou05"] for r in base_runs]
    base_mean = statistics.fmean(base_val) if base_val else float("nan")
    base_std = _std(base_val)
    noise = max(NOISE_FLOOR, 2 * base_std) if len(base_val) > 1 else NOISE_FLOOR

    rows = []
    for name in sorted(groups):
        runs = groups[name]
        val = [r["val_full"]["f1_iou05"] for r in runs]
        test = [r["test"]["f1_iou05"] for r in runs]
        val_mean = statistics.fmean(val)
        delta = val_mean - base_mean if base_val else float("nan")
        if not base_val:
            verdict = "no baseline"
        elif name == baseline:
            verdict = "baseline"
        elif delta > noise:
            verdict = "better"
        elif delta < -noise:
            verdict = "worse"
        else:
            verdict = "no detectable difference"
        rows.append({
            "group": name,
            "seeds": len(runs),
            "val_f1_mean": round(val_mean, 4),
            "val_f1_std": _fmt(_std(val)),
            "test_f1_mean": round(statistics.fmean(test), 4),
            "test_f1_std": _fmt(_std(test)),
            "delta_val_vs_baseline": _fmt(delta),
            "noise_band": round(noise, 4),
            "verdict": verdict,
        })
    return rows


def _fmt(value: float) -> float | str:
    return "n/a" if isinstance(value, float) and math.isnan(value) else round(value, 4)


def write_tables(rows: list[dict[str, Any]], phase: str, baseline: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{phase}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / f"{phase}.md"
    lines = [
        f"# {phase} summary (protocol P2)",
        "",
        f"Baseline group: `{baseline}`. Noise band = max(0.015, 2 x std of the baseline's full-validation F1@0.5).",
        "Full-validation F1@0.5 decides the verdict. Test F1@0.5 is for reporting only.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[c]) for c in COLUMNS) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", required=True, help="prefix of exp_id before the first underscore, e.g. p2")
    parser.add_argument("--baseline", required=True, help="group name of the baseline, e.g. p2_rgb")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "summary")
    args = parser.parse_args(argv)

    results = load_results(args.phase)
    if not results:
        print(f"no result.json for phase {args.phase}", file=sys.stderr)
        return 1
    rows = build_rows(results, args.baseline)
    csv_path, md_path = write_tables(rows, args.phase, args.baseline, args.out)
    print(f"wrote {csv_path} and {md_path} ({len(results)} runs, {len(rows)} groups)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
