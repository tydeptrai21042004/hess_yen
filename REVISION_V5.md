# V5 — adaptive Givens-plane authentication and distortion-compensated spectral recovery

Base archive: `yen_iwt-main(4).zip`, commit `d3b3653fd0d7b56377a53f2a99709b2ea225f8e1`. Overlay these files at repository root. Original images, color logo, four literature-derived baseline implementations and all 60 attacks are unchanged. One official proposal remains. Use a fresh result directory and regenerate deployment metadata.

## Mathematical core

For each 4x4 carrier A and each of six row pairs (p,q), compute the leading left-singular-vector radius r, absolute angle theta, row energy E and certified margin m using the existing Gram perturbation bound. With beta=asin(m/sqrt(2)), the worst-bit distortion cost is 4 E sin^2((|theta-pi/4|+beta)/2). Minimize over admissible planes for each block, then select the 255 lowest-cost distinct blocks. This exactly minimizes the stated separable worst-bit floating-point cost under the fixed admissibility constraints; it does not establish global optimality of rounded RGB PSNR. Orthogonal rotations preserve singular values before quantization. The certificate applies to bounded perturbations of aligned carriers only. The V5 IDs pack block index and plane into an integer (1024+6*block+plane); both are included in the HMAC. The cap parameter is retained for API compatibility, not an active constraint in this exact global selection.

## Recovery and verification

The authenticated record includes a base64-encoded 128x128 original-host luminance thumbnail (16 KiB before encoding; 21,848 base64 characters). The verifier tries the direct hypothesis, a bounded ECC affine registration if warranted, then rotation hypotheses. E10 exhaustive diagnostic mode evaluates rotations only. Affine angles in CSV are approximate diagnostics, not a sufficient description of the transform. The payload uses the selected observation, conservative missing-region mask, paired monotone intensity compensation and thumbnail fill only for unavailable payload regions. Rejected trials may be reconstructed diagnostically, but `recover` releases only authenticated results, clipped to the valid grayscale/RGB range. Reference-filled pixels never enter authentication; unavailable carriers are erased. Mask detection and affine/photometric fitting are heuristic and cannot guarantee correct recognition of all missing regions or arbitrary attack types. The descriptor distance test and HMAC are retained; this is not exact cryptographic image integrity or blind recovery.

The BCH decoder implements Forney syndrome elimination, Berlekamp–Massey, Chien search, and a finite-field Vandermonde solve for erased symbols, followed by syndrome/padding checks. Guaranteed correction is for 2e+s<=36 with correctly identified erasures. Candidate search uses confidence ranks, not true bits. HMAC verification remains mandatory. E11 exports `erasure_results.csv`. The main comparison reports raw NC, clipped NC, watermark PSNR/SSIM, ASR and authorized NC. Calibration selects JSR first subject to mean PSNR>=45 dB, mean SSIM>=.98 and perfect clean authentication; infeasible fallback is explicitly flagged. The calibration subset now includes photometric, geometric and severe-noise conditions. The (.5 default alpha, tau=10) combination is included, not hard-locked.

## Evidence and limitations

Local validation passed 100 hard BCH tests, 500 error/erasure boundary cases, clean grayscale and both RGB sizes, metadata round trips, wrong-key/record rejection, numerical optimality and perturbation checks. A targeted comparison on NB0025, NB0196, NB0232, grayscale 64, same half-default alpha and tau=10, 11 selected attacks per host (plus clean), yielded V4-style vs V5: host PSNR 45.734/46.303 dB, raw NC .4897/.8600, clipped watermark PSNR 18.958/21.143 dB, ASR .4545/.6061, JSR .0909/.5455. These are calibration-only results, not a full benchmark. Severe Gaussian noise and median filtering remain difficult; occlusion recovery NC is diagnostic when authentication rejects. The V4 reference is a matched-parameter control rather than a byte-identical old software/runtime replay. Historical ablations retain fixed planes; the four V5-specific controls help separate effects. No claim of literature-first novelty or baseline superiority is made. Full calibrated E01–E21 results are not yet established. Registration and soft decoding may increase runtime, and metadata must be counted. Negative-control NC can be high because of watermark-dependent auxiliary matrices; do not treat NC alone as proof of genuine recovery.

## Run

`python main.py --validate`

`python main.py --profile smoke --workers 2 --out results/v5_smoke`

`python main.py --profile extended --workers 4 --out results/v5_extended`

Existing `data/watermark_color/logo_img.png` is preserved (SHA256 e178698e5f54a76beada65eac73d12aa96b8e7268110440f07bb285932b001fc). E21 retains 64 and 128 RGB sizes. The full experiment has 118,950 E01+E02 reported rows and 7,930 E21 rows, in addition to calibration and supplementary experiments. Kaggle 12-hour completion is not guaranteed. Use checkpoint resume with matching protocol, never mix with V4 results.
