> Historical legacy protocol only. This document describes the archived IWT–Schur–SVD method, not the active Hessenberg proposal. See `README.md` and `PROPOSAL_REFERENCE_PATCH.md` for the corrected active protocol.

# Image watermarking: experimental revision

One proposal method: IWT–Schur–SVD grayscale watermark payload plus distortion-aware Givens authentication, HMAC-SHA256 (128-bit tag), BCH coding (255 carriers), and a fixed rotation search. The verified rotation correction is now applied to the payload as well as authentication. No attack identity or original watermark is supplied to the extractor. This is an auxiliary-metadata-based, not blind, method. HMAC is symmetric authentication, not a public-key signature or proof of complete content integrity.

## Dataset
`data.zip` is the exact user-supplied `data(1).zip` (22 RGB 512x512 host images; 2 actual watermark files). `host_train/` contains 9 calibration hosts; `host/` contains 13 test hosts, including Lenna. Both `Cc.logo.circle.png` and `wm.png` are used at 64, 128 and 256 pixels square. No synthetic host or watermark. No validation split is introduced. The split follows the archive; historical independence has not been established.

## Installation and execution
```bash
python -m pip install -r requirements.txt
bash run_smoke.sh
WORKERS=4 bash run_all.sh
```
On Windows use WSL. The implementation is CPU-based, not CUDA. JPEG2000 and WebP require corresponding Pillow codecs; validation fails explicitly if unavailable. Use `SIZES=64` for a smaller pilot; use a separate `OUT` for changed protocols. Full benchmarking can be expensive; primary case CSV files are atomically saved and can be resumed with the same protocol. Supplementary experiments write interim CSVs but are rerun from the beginning if interrupted. Calibration and full supplementary experiments are not guaranteed to fit any specific time limit.

## Algorithms
- Proposal method
- Liu–Tan (2002), Ganic–Eskicioglu (2005), Luo et al. (2021), Moulick et al. (2016), all equation-derived and adapted to the same luminance protocol. See `REFERENCES.md` for citations and restrictions. The Moulick baseline requires reference host luminance. The Luo literal authentication reproduction can fail even on clean images; its corrected adaptation is only an ablation. Neither unsigned methods nor the reference-assisted method is credited with invented authentication.

## Experiments
| Experiment | Scope | Outputs |
|---|---|---|
| Main robustness and imperceptibility | 13 test hosts × 2 watermarks × 3 sizes × 5 methods × 61 conditions | test/all_results.csv and summaries |
| Ablation | Same hosts, watermarks, sizes and conditions; 11 variants plus proposal reference | test/all_results.csv, group column |
| Capacity | All three grayscale sizes, nominal payload and metadata/carrier overhead | extra/mathematical.csv, summary_by_size.csv |
| Hyperparameter sensitivity | 13 one-factor settings, 9 calibration hosts, 2 watermarks, 3 sizes, 9 diagnostic conditions | extra/hyperparameter.csv |
| Matched-quality operating points | calibration-selected strengths targeting 40, 43, 45, 48 dB; 9 diagnostic conditions on test hosts | extra/pareto_*.csv |
| Mathematical validation | IWT/Arnold reconstruction, Schur/SVD residuals, Givens orthogonality and spectrum preservation, distortion identity, post-rounding bit margin | extra/mathematical.csv |
| Security | genuine, wrong key, unwatermarked, wrong host/watermark, altered record and altered matrices; exact binomial intervals | extra/security_*.csv |
| Timing | embedding and extraction milliseconds per case | test/all_results.csv and extra CSVs |
| Statistical analysis | host-level bootstrap, paired Wilcoxon and Holm correction | extra/host_bootstrap.csv, paired_wilcoxon.csv |

60 attacks are applied in the primary and ablation runs, plus a separate clean condition. The diagnostic subset in supplementary studies is drawn exclusively from the same 60-setting registry; it does not introduce additional attack definitions. One fixed seed (1234) is shared between methods. The 60 settings are generated in `attack_protocol.csv`.

PSNR and SSIM measure the watermarked host before attack. NC (raw and clipped), thresholded BER (threshold 128; not grayscale bitplane BER), MAE and RMSE measure recovered watermark. For multi-band methods the mean over the recovered bands is reported without best-band oracle selection. ASR is undefined for unsigned methods; do not coerce missing values to zero. `authorized_nc` is present only when authentication succeeds; ordinary NC is diagnostic and may be present for rejected cases. `nc_unaligned` records payload NC before verified correction. Matched-quality candidates are chosen only on calibration hosts; a target outside 1 dB of calibration mean is flagged rather than represented as matched. Test PSNR is reported separately. Security intervals concern the specific empirical test protocol, not cryptographic proofs.

## Ablations
Unsigned payload; corrected Luo-style signature; no distortion-cost filter; fixed margin; no synchronization; no ECC; direct singular-vector update; no Schur; no Arnold; no singular-gap eligibility; no radius eligibility. The no-ECC comparison changes carrier count (255 versus 128), so it is not a matched-rate coding comparison. No Schur is a redundancy test, not a claim of improved performance.

## Running experiments and limitations
`run_smoke.sh` is a small execution check, not a journal benchmark. Full result tables are generated by `run_all.sh`; no precomputed results are included; all outputs are generated locally when the scripts run. Timings depend on hardware. Baseline parameter tuning is limited to the documented candidate grid. The proposal's default parameters are unchanged; sensitivity and Pareto runs do not silently tune the primary results on test images.
