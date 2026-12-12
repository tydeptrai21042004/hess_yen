# Manuscript dual-domain Hessenberg watermarking

The sole active proposal is `methods/proposed.py`, an RGB-array adapter of the supplied `Hess_new_SHA_edit.py`. The unmodified reference is included at `tests/reference_hess_sha.py`. The older IWT/SVD and authentication proposals remain archived in `methods/legacy_proposed*.py` and accessible via `legacy_main.py`; historical outputs (including `validation/smoke_*.csv`) must not be mixed with this version.

## Algorithm and conventions

Blue channel, 4×4 blocks, 32×32 binary watermark (1,024 bits), 10 Arnold iterations with the reference row/column convention, SHA-512 seeded logistic-map placement (r=3.99, 100 warmup steps, NumPy argsort), reference key `KB123`, T=0.04, q=25. Every bit is repeated five times, producing 5,120 unique block positions and flags (0=Q, 1=H). Both candidate modifications are unconditional, with the exact reference piecewise H update and minimum floating-point MSE selection (ties select Q). Clip to [0,255], then round. Extraction uses the reference threshold rules, groups five consecutive repeated bits, applies majority voting, and inverts Arnold scrambling. No IWT, SVD, conditional safety margin, tuning, authentication or repair. Q-only and H-only are ablation controls.

The active dataset and CLI use OpenCV decoding, grayscale conversion and nearest-neighbor resizing, threshold >127, as in the supplied script. RGB PSNR/SSIM and binary cosine NC are used; zero/zero NC is 1, zero/nonzero is 0. The adapter fails explicitly on embedding exceptions rather than silently dropping flags (which would corrupt the reference's positional correspondence). Extraction retains the reference's zero-bit fallback. Larger or smaller square watermarks are capacity-study extensions; the supplied file itself fixes size at 32. The reference key is a reproducibility setting, not a security claim.

## Run

```bash
python -m pip install -r requirements.txt
python main.py --validate
python main.py --profile smoke --workers 2
python main.py --profile full --workers 4
python main.py --profile full --experiment E01,E02,E06 --out results/reviewer --workers 4
```

`run_all.sh` and `run_smoke.sh` use the active runner. `--list` lists supported stages, `--dry-run` shows the protocol, `--sizes 16,32,57` overrides the binary watermark size, and `--resume` is automatic for identical protocols. Use a new output folder when changing the protocol. CSV and ZIP output; no plots in the active runner (`--no-plots` accepted for compatibility). Full and pilot use the ten manuscript hosts and both watermarks; extended adds three test hosts and additional attacks; smoke uses two hosts, the nonconstant `wm.png` watermark and five conditions including clean. Full profiles retain both dataset watermarks; `payload_ones` and `degenerate_payload` label constant inputs in result rows, and a warning is printed. `Cc.logo.circle.png` becomes all-zero at 32×32 under the reference OpenCV decoding. Its NC is not meaningful as a robustness measure; do not use pooled results including that payload as evidence of robustness. Capacity defaults to sizes 16,32,57. With fivefold repetition, a 512×512 host has 16,384 blocks and at most 3,276 information bits (57×57 square). 64×64 and 128×128 are invalid.

| Stage | Content |
|---|---|
| E01 | Main proposal and existing repository baselines, clean + 12 single + 6 combined attacks |
| E02 | Q-only, H-only and full proposal ablations |
| E03 | Binary capacity |
| E06 | Block distortion and Q/H selection diagnostics |
| E08 | Runtime summaries |
| E09 | Descriptive paired NC comparisons |
| E13 | Combined attacks |
| E22 | Spatial deletion and crop/resize |

Other historical authentication/color-payload stages are explicitly unsupported by the active runner. Use `legacy_main.py` only for historical research.

## Baselines and attacks

`methods/baselines.py` is unchanged. Its Liu–Tan (2002), Ganic–Eskicioglu (2005), Luo (2021), and Moulick (2016) methods are **not** manuscript references [9], [11], [21], [31]. They receive the same binary payload represented as 0/255, and their extracted subbands are averaged then thresholded at 128. Strengths use original repository 64-pixel default settings, adapted without calibration. These are exploratory comparisons, not distortion-matched or native reproductions of the manuscript baselines. Exact implementations of the manuscript comparators are still required.

Attack conventions are documented in `framework/manuscript_benchmark.py` and `framework/attacks.py`: seeded rectangular 50%-area fixed-canvas deletion, clockwise/counterclockwise bilinear rotation, luminance histogram equalization, Pillow sharpness and 5-tap binomial low-pass. Same seeds and attack configurations across methods. These conventions are not asserted to exactly reproduce the original paper. Failures remain visible; no acceptance gate or silent correction is used.

## Standalone CLI

```bash
python cli.py embed --image data/host/airplane.bmp --watermark data/watermark/wm.png --metadata flags.npz --output watermarked.png --key KB123
python cli.py extract --image watermarked.png --metadata flags.npz --output recovered.png --key KB123
```

Metadata stores the algorithm version, repeated-bit flags, dimensions, watermark size, parameters and iteration count, not the original host/watermark or key. Extraction is semi-blind, not authenticated.

Old flags and checkpoints cannot be reused. `python main.py --validate` compares exact output pixels, flags and recovered watermarks against the supplied script and checks representative attacked images. See `PROPOSAL_REFERENCE_PATCH.md` for validation scope.
