# V4 revision — certified orthogonal authentication and RGB payloads

## Migration

Overlay the changed-file archive on commit `6ff4fed54a02b758771a45c85edba80157dd0e3f`. No original host or grayscale watermark files are removed. `data/watermark_color/logo_img.png` contains the exact supplied PNG bytes. Use a fresh results directory and regenerate metadata: the HMAC domain and authenticated record format changed. The previous metadata format is not accepted. The public benchmark key is not a deployment key.

## Mathematics

Direct SVD replaces Schur followed by SVD, since orthogonal similarity preserves singular values. Schur is an ablation, not part of the primary method. This does not assert pixelwise equality under all SVD conventions.

For a 4-by-4 carrier A, let s1 >= s2 be the two leading singular values, u a leading left singular vector, r = hypot(u[1],u[2]) and g = s1^2-s2^2. For a perturbation E satisfying ||E||_2 <= epsilon, the left Gram matrix perturbation has norm <= delta = 2*s1*epsilon + epsilon^2. If delta < g, Weyl's eigenvalue bound and projection of the perturbed eigenvector onto the orthogonal complement of u give sin(angle) <= delta/(g-delta). Aligning signs gives vector distance <= sqrt(2)*sin(angle), while d(u)=|u[1]|-|u[2]| is sqrt(2)-Lipschitz. Thus |d(u')-d(u)| <= 2*delta/(g-delta). This is sufficient, not necessary. It refers to an aligned floating-point carrier and a leading eigenvector with a simple eigenvalue; rounding/clipping and geometric attacks may violate the assumed perturbation budget.

The Givens update G(theta)A preserves singular values before rounding. Its exact squared Frobenius distortion is 4*E_rows*sin(theta/2)^2, with E_rows the sum of squared row norms of the rotated pair. For folded initial angle theta0 and normalized margin m, the angular decision boundaries are pi/4 +/- arcsin(m/sqrt(2)). Projection onto the required angular half-interval is the minimum-angle feasible update. V4 sets m=max(0.03,1.01*bound/r), rejects margins >0.25, and ranks admissible carriers by worst-bit rotation cost. With fixed margins, fixed eligibility and independent additive costs, choosing the 255 smallest costs minimizes that objective: any other subset can exchange a more expensive selected carrier for a cheaper unselected carrier. This is not an optimization theorem for final RGB PSNR or attack robustness. The old pool fraction cap is retained for API/ablation compatibility but does not change the optimal selection when capacity is adequate. `tau` now denotes epsilon, with default 5, not the old gap-proxy coefficient.

## Authentication and efficiency

The HMAC binds a canonical record containing a spatial 8-by-8 grid of quantized mean RGB values from the pre-authentication image, the threshold and payload layout. A tag match is necessary but not sufficient: the aligned received descriptor must have mean absolute normalized difference <= the authenticated threshold. Threshold candidates are selected only on calibration hosts, with the same quality/NC criterion as other methods. No exact-integrity or collision-resistance guarantee is claimed for this perceptual descriptor. Carrier transplantation, local changes, unrelated hosts, descriptor tampering, wrong keys and unwatermarked controls are measured. Small or adaptive modifications may still be accepted. The original SVD payload also admits high unconditional NC on negative images, which is explicitly measured, not interpreted as evidence of ownership.

Search order is (abs(angle), angle); a successful tag and content match terminates ordinary verification. E10 can request exhaustive mode. `n_hypotheses` and `verified_hypotheses` count only evaluated candidates; `available_hypotheses` records the complete grid. The first successful angle is identical to priority-selected exhaustive search for identical scoring and predicates. Luminance is cached per search. E01/E02/E21 embedding times include carrier geometry and content-record preparation; extraction uses one aligned payload recovery, and metric computation is excluded. These are CPU elapsed-time measurements; JIT warmup and operating-system variability can affect results.

## Comparison protocol

Four literal literature-derived primary baselines are retained. A corrected Luo adaptation is separate in E02; it is not a faithful reproduction claim. All five methods maximize mean attacked NC subject to mean calibration PSNR >=45 dB and SSIM >=0.98. Candidate sets differ by method. Fallbacks when the common floor cannot be met are explicitly marked in `calibration_selected.csv` (and E21 `color_calibration_selected.csv`); do not present such comparisons as matched-quality. Clean authentication feasibility and ASR are separate; unavailable authentication is missing, not zero. E05 targets 40,45,50 dB and records infeasible targets without testing them as matched points. Baseline equations have not been independently revalidated against the original full texts in this revision. The original-host requirement for Moulick and watermark-dependent auxiliary matrices remain; none of these methods should be described as equally blind. Array storage bytes are not necessarily compressed file bytes. The compressed proposal NPZ is measured separately in E17.

## E21 RGB watermark

P(W) = [[R,G],[B,0]] is a linear Frobenius-isometric packing; unpacking reads the three blocks exactly. RGB 64 and 128 map to packed 128 and 256, respectively. The unused quadrant is excluded from recovery metrics. The original logo is not converted to grayscale; alpha is composited onto white before resizing (the supplied image is fully opaque). All five methods receive the identical packed matrix. A 256 RGB watermark would require a larger spectral capacity and is intentionally not supported. E21 is included in every profile; `--sizes` affects grayscale only. Full runs use the existing 9 calibration and 13 test hosts, with 60 attacks plus clean, yielding 7,930 planned rows. Smoke uses two hosts and five conditions, yielding 100 rows. RGB NC, per-channel NC, clipped NC, watermark PSNR/SSIM, MAE, CIEDE2000, host PSNR/SSIM, ASR, joint success, timing and array storage are reported. For multiband baselines, all four recovered watermark scores are averaged and the four NCs retained. Negative controls and diagnostic images are exported; images labeled rejected are not authenticated recoveries.

## Commands

```bash
python main.py --validate
python main.py --profile smoke --experiment E21 --out results/v4_color_smoke --workers 2
python main.py --profile extended --out results/v4_extended --workers 4
```

Full calibrated results are not bundled. The patch adds no additional dependencies and does not introduce a second official proposal. See local validation and smoke output before making empirical claims. The full benchmark can be CPU-intensive; no hard completion-time guarantee is made.
