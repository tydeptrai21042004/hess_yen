# Manuscript dual-domain Hessenberg watermarking

The sole active proposal is `methods/proposed.py`, implementing equations (1)–(15) of *An improved embedding algorithm for color image watermarking using Hessenberg decomposition*. The older IWT/SVD and distributed IWT–Hess–SVD authentication proposals are archived in `methods/legacy_proposed*.py` and accessible through `legacy_main.py`, `legacy_cli.py`, `legacy_configs/` and `LEGACY_README.md`. Historical outputs must not be mixed with active results.

## Algorithm and conventions

Blue channel, 4×4 blocks, 32×32 binary watermark (1024 bits), Arnold scrambling, SHA-256 keyed block placement, original Q/H candidate rules, floating-point minimum squared Frobenius distortion (ties select H), one auxiliary flag per bit (0=Q, 1=H). Parameters frozen at q=17.528, m_Q=0.0088, m_H=0.300. No IWT, SVD, authentication, error correction, redundancy or post-embedding repair in the proposal. Q-only and H-only are ablation controls.

This is an equation-level reimplementation, not the original authors' code. Unspecified details use hash-ranked block indices, UTF-8 key serialization, seven Arnold iterations, nearest integer rounding/clipping, nearest-neighbor watermark resizing and threshold >=128. RGB PSNR/SSIM and binary cosine NC are used; zero/zero NC is 1, zero/nonzero is 0. Clean extraction errors are possible; no claim of identical manuscript results is made. The original parameter search is not rerun; published final parameters are used directly.

## Run

```bash
python -m pip install -r requirements.txt
python main.py --validate
python main.py --profile smoke --workers 2
python main.py --profile full --workers 4
python main.py --profile full --experiment E01,E02,E06 --out results/reviewer --workers 4
```

`run_all.sh` and `run_smoke.sh` use the active runner. `--list` lists supported stages, `--dry-run` shows the protocol, `--sizes 32,64` overrides the binary watermark size, and `--resume` is automatic for identical protocols. Use a new output folder when changing the protocol. CSV and ZIP output; no plots in the active runner (`--no-plots` accepted for compatibility). Full and pilot use the ten manuscript hosts and both watermarks; extended adds three test hosts and additional attacks; smoke uses two hosts, one watermark and five conditions including clean. Capacity defaults to sizes 16,32,64,128. The theoretical limit is 128×128 bits for a 512×512 host.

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
python cli.py embed --image data/host/airplane.bmp --watermark data/watermark/wm.png --metadata flags.npz --output watermarked.png --key example-key
python cli.py extract --image watermarked.png --metadata flags.npz --output recovered.png --key example-key
```

Metadata stores the auxiliary flags, dimensions, watermark size, parameters and iteration count, not the original host/watermark or key. Extraction is semi-blind, not authenticated.
