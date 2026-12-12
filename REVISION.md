> Historical revision notes. The current changes superseding this document are described in `REVISION_V4.md`.

# Revision patch — IWT–Schur–SVD + Givens/HMAC/BCH

Apply these files at the root of the existing repository, overwriting matching
files. No dataset or baseline implementations need to be replaced. Use a new
output directory because the revised source hash invalidates old checkpoints.

```bash
python -m pip install -r requirements.txt
python main.py --validate
python main.py --profile smoke --experiment E01,E02,E07,E11 --workers 2 --out results/revised_smoke
python main.py --profile pilot --workers 4 --out results/revised_pilot
# All three payload sizes:
python main.py --profile full --workers 4 --out results/revised_full
# Rebuild the compact output from a completed run:
python main.py --export-only --out results/revised_pilot
```

## Algorithm changes
- Keep 128-bit HMAC and BCH(255,131), t=18. Carrier selection ranks a low worst-bit-cost pool using normalized gap-times-radius stability minus normalized rotation cost. This is a deterministic proxy/Lagrangian ranking, not a global constrained optimum. Margin uses singular gap times radius, with the original admissibility limits. No attack identity or original watermark is used in verification.
- Bounded Chase list: hard BCH plus seven flip patterns over three least reliable scores. Every accepted candidate must match the HMAC. The list does not guarantee correction beyond 18 errors. This is not a full soft BCH error/erasure decoder.
- Extraction computes singular values directly rather than repeating the orthogonal Schur similarity, which preserves singular values. Embedding and the no-Schur ablation remain distinct.
- Proposal calibration chooses one strength and margin per payload size on the original nine training images only, using seven predefined calibration attacks. It prefers a feasible mean PSNR >=45 dB, mean SSIM >=0.98 and clean ASR=1, then joint success. If none is feasible, the CSV explicitly flags the fallback; the floor is not guaranteed on test images. The eight candidates are a finite grid, not continuous optimization. Smoke uses defaults intentionally.
- Rotation search retains the original fixed grid. Full affine registration and content-bound authentication are not implemented in this patch; those require a separate validated model and threat definition.

## Experimental and output changes
- All 60 attacks and clean are retained, with original data split and four existing baselines. E02 includes legacy carrier, legacy margin, hard-BCH and original-version controls. E02 reuses E01 proposal rows, preserving group identity. The original-version control uses original parameters and hard decoder, but uses the equivalent direct SVD extraction.
- E01 stores pre-authentication, post-authentication and auth-only PSNR/MSE, explicit auth_status, attack_changed, attack PSNR, verification timing and diagnostic decode counts. A rejected image is not a failed execution. Per-attack errors are recorded; failed embedding batches fall back to method isolation. Missing trial values remain NaN, not fabricated zeros.
- Publication folder includes dedicated per-attack authentication, distortion, joint success, security, failure and host-bootstrap tables. ASR overall includes all planned proposal rows; ASR valid excludes execution errors. JSR requires accepted AND NC >= threshold. NC uses the existing raw-cosine definition; authorized NC only includes accepted trials. Exact binomial intervals are descriptive; host-bootstrap intervals account for repeated attacks on each image. E21–E23 are derived tables rather than redundant independent runs.
- E07 includes key-bit, local content, collage and carrier-transplant stress tests (E24 equivalent). These are negative-policy probes, not a claim that metadata authentication guarantees pixel integrity. Public benchmark key is for reproducibility only; deployments must use a private key.
- Final ZIP excludes checkpoints, caches and automatic duplicate graphics. Large primary tables are gzip CSV; original per-experiment outputs remain on disk. `--export-only` regenerates the publication subset. The source hash prevents mixing old runs with this revision.

## Validation status
The original independent validation script passed after initial method changes; E01 smoke completed 50 planned rows on two test hosts, one watermark and five conditions, without execution errors. E02 smoke started and completed the first host, but the full run did not finish within the local execution limit. The new Chase test and final compilation are checked separately. Pilot/full/extended, complete security, and empirical improvement are not certified; run the supplied commands before drawing conclusions. Targets are goals, not measured results. No new dataset or benchmark references were added.
