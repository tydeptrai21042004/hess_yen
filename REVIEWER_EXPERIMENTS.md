# Additive reviewer experiment supplement

Apply these two new files at the repository root of `hess_yen-main(1).zip`. No existing file is overwritten. The runner checks the SHA-256 of `methods/proposed.py` before running. Its reference settings are T=0.04, q=25, repetition=5, Arnold=10, SHA-512 seeded logistic map, the existing key, and the original Q/H candidates and selection. The final proposal is not tuned or changed. Parameter and domain variants are explicitly experimental controls.

## Commands

```bash
python -m pip install -r requirements.txt
python reviewer_experiments.py --profile smoke --workers 2 --out results/reviewer_smoke
python reviewer_experiments.py --profile full --workers 4 --out results/reviewer_full
python reviewer_experiments.py --historical-only --out results/reviewer_original_figures
```

The old `main.py` remains available; the supplement does not modify existing outputs. Re-run the same supplement in the same directory only with identical protocol; per-case CSVs are regenerated. Use another output directory for a new protocol. The full profile uses the 10 manuscript hosts, all nonconstant supplied watermarks, 12 original single-attack labels and six combined-attack labels, three shared attack seeds for each non-clean condition, and five serial timing repetitions after warmup. Deterministic attack repetitions are identical by design. The smoke profile uses airplane/Girl, three attack conditions plus clean, one seed, and two timing repetitions. Existing repository attack implementations are reused and not claimed identical to the original authors' attack code. The all-zero `Cc.logo.circle` payload under reference preprocessing is excluded from inference; it is listed in protocol and coverage metadata.

## Outputs and reviewer mapping

| Output folder | Reviewer relevance |
|---|---|
| E01_E02_paired | NC/BER/PSNR for frozen proposal, Q-only, H-only and four legacy adapted controls, with shared attack realizations. |
| E04_sensitivity | One-at-a-time T and q variation (diagnostics only, no parameter selection for final proposal). |
| E05_matched_internal_controls | Internal single-domain controls selected by absolute clean PSNR gap, never NC. The target is the fixed proposal's PSNR. The nearest grid point is reported even if it fails the 0.5 dB tolerance; use only matched rows for matched-quality claims. Q-only may have no feasible match. |
| E06_distortion | Raw and post-rounding distortion, selected domain, numerical minimum rule and H-domain q^2/4 bound checks. These do not prove new mathematical novelty. |
| E08_runtime | Serial warm-up plus repeated embedding/extraction timings; one BLAS thread; no attack, I/O, or metric evaluation in timing. |
| E09_statistics | Host-aggregated paired mean NC difference, host bootstrap 95% interval, two-sided Wilcoxon and Holm-adjusted p-values across the generated tests. Counts of paired observations and wins/ties/losses. Smoke is not inferential evidence. |
| E10_voting | Same embedded images and flags; compare extraction with 1, 3 and 5 votes. This measures voting benefit, not the effect of embedding with fewer repetitions. Five-vote result checked against the unchanged extractor. |
| E11_overhead | Useful and gross payload, required flag bits, ideal packed bytes, unpacked uint8 bytes, estimated LF-delimited text bytes. Key and other protocol metadata excluded. |
| E07_E12_historical | Source-transcribed NC rows for original manuscript Figures 6–8, direct historical [21] comparison, and LaTeX tables bolding all tied displayed row maxima. Historical results are not fresh outputs from the frozen Python proposal. |

The manuscript's exact comparator implementations [9], [11], [21], and [31] are **not** in the supplied repository. The four existing adapted controls are not substitutes for those references. Reference [21]: Nha, Thanh & Phong, *Applied Intelligence* 53 (2023), 25467–25489, DOI 10.1007/s10489-023-04903-y. Its institutional repository (https://eprints.lqdtu.edu.vn/id/eprint/10892/) does not provide full text. Obtain the authors' original baseline code and verify its equations/settings before generating new direct comparisons. No fake baseline is supplied. E05 matches only the internal Q/H controls, not the external comparators. Existing controls use the configuration in framework/manuscript_benchmark.py; q/T columns apply to Hessenberg variants only. The historical tables do not regenerate watermark thumbnails; use the bold values to revise the original figures or insert the NC tables separately. 

The supplied manuscript's conditional safe-zone, SHA-256 selection, and optimized parameters differ from the frozen Python implementation. New results must be described with the actual frozen algorithm, not attributed to the old manuscript algorithm. The reviewer can still judge the scientific novelty or improvements insufficient after these additional tests.

## Complexity accounting

For B=floor(M/4)*floor(N/4) possible blocks and L=5*n^2 repeated bits, the frozen block selector generates B logistic samples and sorts them: O(B log B) time and O(B) storage. Arnold scrambling takes O(k*n^2) for k iterations. At fixed 4x4 block size, both candidate reconstructions and Hessenberg factorization have constant per-block cost; embedding/extraction use O(L) block operations, in addition to selection and image array copying. For variable block dimension d, the dense factorization/reconstruction cost is O(L*d^3). Minimum candidate selection only guarantees lower pre-rounding distortion than either candidate, not lower NC errors. The serial timing tests measure the actual implementation rather than decomposition flop counts alone.
