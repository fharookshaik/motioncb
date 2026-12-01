"""Audit (runbook R5): recompute the headline numbers from the result files and check them against the documents.

Usage:
    uv run python scripts/check_numbers.py

Checks:
1. Headline numbers in docs/RESULTS.md, release/MODEL_CARD.md, and README.md match the result files (to the printed precision).
2. The national gate reports in experiments/national*/gate_31UGQ.md match the stated ratios.
3. Phase 1 and Phase 0 checkpoints still match the SHA-256 values in the backup manifest (when the backup exists).
4. The release folder is complete, and the weights match release/SHA256SUMS.txt.
5. Stale claims are absent: the old 384 px gate PASS, and the old national recall 0.238.
6. Source scan: selection code does not read the test split (listed for manual review, not a hard failure).

Exit code 0 if every hard check passes, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
DOCS = {
    "RESULTS": REPO / "docs" / "RESULTS.md",
    "MODEL_CARD": REPO / "release" / "MODEL_CARD.md",
    "README": REPO / "README.md",
}
BACKUP_MANIFEST = Path.home() / "motioncb_backup" / "MANIFEST.txt"

failures: list[str] = []
passes: list[str] = []


def check(ok: bool, label: str) -> None:
    (passes if ok else failures).append(label)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- 1. headline numbers ----------
rgb = [load(EXP / f"p2_rgb_s{s}" / "result.json") for s in (42, 43, 44)]
val_mean = sum(r["val_full"]["f1_iou05"] for r in rgb) / 3
test_mean = sum(r["test"]["f1_iou05"] for r in rgb) / 3
folds = [load(EXP / f"p4_block_f{k}" / "result.json") for k in range(5)]
fold_val = [r["val_full"]["f1_iou05"] for r in folds]
fold_test = [r["test"]["f1_iou05"] for r in folds]
logo = {g: load(EXP / f"p4_logo_{g}" / "result.json")["test"]["f1_iou05"] for g in ("north", "east", "west", "south")}

national = text(REPO / "experiments" / "summary_s512" / "national.md")
row = re.search(r"^\| 0\.25 \| 0\.5 \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", national, re.MULTILINE)
nat_p, nat_r, nat_f = (float(x) for x in row.groups())

minarea = load(EXP / "summary" / "minarea_report.json")
base = minarea["p2_rgb_s42 (baseline, no min-area change)"]["1.0 ha"]["f1_05"]

eff = {r["model"]: r for r in (dict(zip(["checkpoint_mb", "chips_per_second", "gpu_memory_used_before_mb",
                                          "km2_per_minute", "model", "params_millions", "peak_vram_gb",
                                          "valid_idle_gpu"], line.split(",")))
                              for line in text(EXP / "summary" / "efficiency.csv").splitlines()[1:] if line.strip())}
final_km2 = float(next(v for k, v in eff.items() if k.startswith("Final"))["km2_per_minute"])

onnx = text(EXP / "summary" / "onnx_parity.md")
onnx_iou = float(re.search(r"mean pixel IoU ([0-9.]+)", onnx).group(1))

expected = {
    "RESULTS": [
        (f"{rgb[0]['val_full']['f1_iou05']:.4f}", "seed 42 val F1"),
        (f"{rgb[0]['test']['f1_iou05']:.4f}", "seed 42 test F1"),
        (f"{val_mean:.4f}", "RGB 3-seed val mean"),
        (f"{test_mean:.4f}", "RGB 3-seed test mean"),
        (f"{sum(fold_val) / 5:.3f}", "fold val mean"),
        (f"{sum(fold_test) / 5:.3f}", "fold test mean"),
        (f"{logo['north']:.4f}", "logo north test"),
        (f"{logo['east']:.4f}", "logo east test"),
        (f"{logo['west']:.4f}", "logo west test"),
        (f"{logo['south']:.4f}", "logo south test"),
        (f"{nat_p:.3f}", "national precision"),
        (f"{nat_r:.3f}", "national recall"),
        (f"{nat_f:.3f}", "national F1"),
        (f"{base:.4f}", "minarea baseline 1.0 ha F1"),
        (f"{onnx_iou:.4f}", "ONNX mean IoU"),
        (f"{final_km2:,.0f}", "efficiency final km2/min"),
        ("2.96", "gate 512 ratio"),
        ("3.12", "gate 384 ratio"),
    ],
    "MODEL_CARD": [
        (f"{rgb[0]['test']['f1_iou05']:.3f}", "seed 42 test F1 (3 dp)"),
        (f"{nat_p:.3f}", "national precision"),
        (f"{nat_r:.3f}", "national recall"),
        (f"{nat_f:.3f}", "national F1"),
        (f"{sum(fold_test) / 5:.3f}", "fold test mean"),
    ],
    "README": [
        (f"{val_mean:.3f}", "RGB val mean (3 dp)"),
        (f"{test_mean:.3f}", "RGB test mean (3 dp)"),
        (f"{nat_p:.3f}", "national precision"),
        (f"{nat_r:.3f}", "national recall"),
        (f"{nat_f:.3f}", "national F1"),
    ],
}
for doc_key, items in expected.items():
    body = text(DOCS[doc_key])
    for value, label in items:
        check(value in body, f"{doc_key}: '{value}' ({label}) appears in document")

# ---------- 2. gate reports ----------
g512 = text(EXP / "national_s512" / "gate_31UGQ.md")
g384 = text(EXP / "national" / "gate_31UGQ.md")
check("= 278 / 94 = 2.96" in g512 and "PASS" in g512, "gate 512 report: PASS at 2.96")
check("= 293 / 94 = 3.12" in g384 and "FAIL" in g384, "gate 384 report: FAIL at 3.12")

# ---------- 3. checkpoint hashes against the backup manifest ----------
if BACKUP_MANIFEST.exists():
    manifest = text(BACKUP_MANIFEST)
    pairs = re.findall(r"^([0-9A-Fa-f]{64})\s+(experiments\\\S+\.pt)\s*$", manifest, re.MULTILINE)
    for digest, rel in pairs:
        path = REPO / rel.replace("\\", "/")
        if path.exists():
            check(sha256(path) == digest.lower(), f"checkpoint hash matches backup: {rel}")
        else:
            check(False, f"checkpoint present: {rel}")
    check(len(pairs) >= 7, f"backup manifest lists the Phase 0 and six Phase 1 checkpoints ({len(pairs)} found)")
else:
    passes.append("backup manifest not found on this machine: hash check skipped (noted)")

# ---------- 4. release folder ----------
release_files = ["LICENSE", "MODEL_CARD.md", "THIRD_PARTY.md", "CITATION.cff", ".zenodo.json", "SHA256SUMS.txt",
                 "weights/best_object_f1.pt", "weights/best_object_f1.onnx"]
for name in release_files:
    check((REPO / "release" / name).exists(), f"release file present: release/{name}")
sums = {}
sums_path = REPO / "release" / "SHA256SUMS.txt"
if sums_path.exists():
    for line in text(sums_path).splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            sums[rel.strip()] = digest
for rel, digest in sums.items():
    target = REPO / "release" / rel.replace("release/", "")
    check(target.exists() and sha256(target) == digest, f"weights match SHA256SUMS: {rel}")

# ---------- 5. stale claims ----------
for key, path in DOCS.items():
    body = text(path)
    check("gate passes on the matched count" not in body, f"{key}: no stale 384 px gate PASS")
    check("0.238" not in body or "not valid" in body or "wrong" in body, f"{key}: old national recall 0.238 only as a correction")
    check("96 (1.02" not in body, f"{key}: no stale '96 (1.02' gate count")

# ---------- 6. source scan (manual review) ----------
review: list[str] = []
for path in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").glob("*.py")):
    for n, line in enumerate(text(path).splitlines(), 1):
        if re.search(r"test_scores|split\s*=\s*[\"']test[\"']", line) and re.search(r"best|select|threshold|choose", line, re.IGNORECASE):
            review.append(f"{path.relative_to(REPO)}:{n}: {line.strip()[:110]}")

print(f"PASS {len(passes)}  FAIL {len(failures)}")
for f in failures:
    print("FAIL:", f)
if review:
    print("Manual review (test split near selection words):")
    for r in review:
        print("  ", r)
else:
    print("Source scan: no test-split reads near selection words.")
sys.exit(1 if failures else 0)
