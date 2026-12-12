# Reference proposal correction

Apply these files at the repository root, overwriting matching paths. The sole active proposal is now the array adapter of the supplied `Hess_new_SHA_edit.py`, preserved byte-for-byte in `tests/reference_hess_sha.py` (SHA-256 `637332d5373f079fb431d923768074742ca700a704b4a2ece7464cd8aefa6e50`). No baseline implementation, attack implementation, image, historical result or legacy algorithm is replaced.

## Verified

- `python main.py --validate`: 44/44 pairs (22 hosts × 2 watermark images) have exactly equal watermarked pixels, flags and clean recovered bits compared with the unmodified reference; four representative attacked-image extraction comparisons also match exactly. Structural and capacity tests pass, including 16×16 and 57×57 and rejection of 58×58.
- `python main.py --profile smoke --workers 2`: E01 50 rows, E02 30 rows, E06 diagnostics complete; zero execution errors. Smoke uses the nonconstant `wm.png`.
- `python main.py --profile smoke --experiment E03 --workers 2`: 24/24 result rows, zero execution errors.
- Standalone CLI: 5,120 flags, zero clean bit errors on airplane / wm.png. Invalid 64×64 active benchmark size rejected.

Equivalence is not a claim of perfect robustness. Eight clean pairs on four calibration hosts (NB0001, NB0215, NB0232, NB1353) exhibit the same decoding errors in both implementations. The OpenCV reference preprocessing maps `Cc.logo.circle.png` to 1,024 zero bits at 32×32; `wm.png` contains 516 one bits. Full runs retain both original files, report payload degeneracy and warn. Constant-payload NC must not be used as meaningful robustness evidence; restrict scientific comparison to nonconstant payloads or agree on a revised preprocessing protocol separately. Full attack benchmarking was not run. Baselines receive the same reference-preprocessed payloads and retain their original algorithms and strength settings. They are not verified native reproductions of the manuscript comparators.

## Intentional adapter differences

- RGB arrays instead of BGR files internally; the blue channel remains the same.
- Explicit failure rather than silently dropping a failed embedding block and misaligning flags; extraction retains the reference zero-bit exception fallback.
- Variable square watermark sizes for capacity experiments, retaining fivefold repetition; the reference script uses fixed size 32. E03 defaults to 16,32,57 instead of impossible 64/128 sizes.
- Q-only/H-only ablations and diagnostic outputs are benchmark extensions, not alternate proposals.
- CLI metadata includes algorithm identity, parameters and repeated-bit flags. Old flags are incompatible. Run with a fresh results directory; old checkpoints and historical CSVs must not be interpreted as results of this proposal.

## Commands

```bash
python -m pip install -r requirements.txt
python main.py --validate
python main.py --profile smoke --workers 2 --out results/reference_smoke
python main.py --profile full --workers 4 --out results/reference_full
```
