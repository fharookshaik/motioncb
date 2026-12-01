# Handoff for the user (MotionCB v1.0.0)

Status: all planned work is finished and audited (`uv run python scripts/check_numbers.py`, 57 checks passed). The
repository is tagged `v1.0.0`. The steps below need your login or your decision.

## 1. Read the results (about 10 minutes)

- `docs/RESULTS.md` (same text as `experiments/FINAL_REPORT.md`). Start with the Corrections section. The earlier
  G-NAT PASS was wrong, and the official national run uses 512 px windows.
- `release/MODEL_CARD.md` for intended use, failure modes, and licences.

## 2. Push to GitHub (needs your credentials)

The code is on `origin/master` at https://github.com/fharookshaik/motioncb. After the final commit and tag, run:

```powershell
git push origin master
git push origin v1.0.0
```

Git used the stored login on this machine for earlier pushes. If the push asks for credentials, use your GitHub account or
a personal access token.

## 3. Create a GitHub release and a Zenodo deposit (needs your login)

1. On GitHub, create a release from tag `v1.0.0`.
2. Upload the contents of `release/weights/` to the release, or to Zenodo, because weights are not in git:
   - `release/weights/best_object_f1.pt` (101 MB)
   - `release/weights/best_object_f1.onnx` (41 MB)
   - Check the hashes against `release/SHA256SUMS.txt`.
3. Connect the repository to Zenodo (GitHub integration) and create the deposit from the release. `release/.zenodo.json`
   supplies the metadata.
4. Paste the DOI into two places:
   - `release/CITATION.cff`, field `doi` (currently `10.5281/zenodo.TBD`)
   - `README.md`, add a citation line near the top
5. Confirm the author name and affiliation in `release/CITATION.cff` and `release/.zenodo.json`. The name `Shaik, Farook` is a
   guess from the git author name and must be checked.

## 4. Optional

- An independent review of `docs/RESULTS.md` and `release/MODEL_CARD.md` by another model or a person. This was in the
  runbook as optional.

## Open points the report states

- Gate G-NAT at the 384 px overlap stride fails (ratio 3.12). The release uses the 512 px fallback (ratio 2.96, passes on the
  area-matched count).
- National precision is a lower bound. Rooftop PV and some unlabelled parks count as false alarms.
- ONNX speed was measured with an unverified execution provider. The parity check passed.
- Most comparisons use one seed. Differences under 0.015 are not resolved.
