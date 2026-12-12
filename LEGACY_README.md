# yen_iwt — V6 watermarking research framework

CPU-only experimental repository retaining the direct IWT–SVD V5 proposal with perturbation-certified minimum-cost adaptive Givens-plane authentication and content binding, HMAC-SHA256 (128-bit tag), BCH error-and-erasure coding (255 carriers), bounded affine synchronization and reference-assisted photometric/missing-region payload recovery. The four literature-derived primary baselines are retained; strengths are calibrated under common quality constraints. Schur remains only as a controlled ablation. The proposal needs auxiliary metadata; it is not blind. See `REFERENCES.md` and `ORIGINAL_PROTOCOL.md` for the original method and baseline reproduction limitations. The original document describes the previous file layout and seed policy, not the new CLI. See `REVISION_V5.md` for the current mathematics, limits and migration notes; V4 notes are historical. V6 adds a second, distributed IWT–Hess–SVD proposal (`proposed_hess`); see `REVISION_V6.md` for its operator, metadata, limitations, calibration and spatial cropping protocol.

## Quick start (Linux / WSL)

```bash
bash setup.sh
source .venv/bin/activate
python main.py --validate
python main.py --list
python main.py --profile smoke --workers 2
```

The dataset is already extracted; there is no download or secondary ZIP extraction step. The supplied images are 512×512 RGB; watermarks are resized to 64, 128 or 256 pixels. Python 3.10–3.12 recommended. Pillow needs JPEG2000 and WebP support. The supplied validation checks those codecs and the mathematical pipeline. GPU is not used.

## Run profiles

```bash
python main.py --profile pilot --workers 4
python main.py --profile full --workers 4
python main.py --profile extended --workers 4
python main.py --profile extended --experiment E10,E11,E13
python main.py --profile full --dry-run
python main.py --profile smoke --experiment E01,E22 --out results/v6_smoke --workers 2
python -m tests.validate_hess --data data --full
```

`smoke` uses two test hosts, one calibration host, one watermark, size 64, five main conditions and reduced diagnostic grids, with uncalibrated baseline defaults. `pilot` uses all hosts and watermarks at size 64; `full` runs E01–E09 at all three grayscale sizes plus E21 and E22; `extended` runs all 22. All profiles include E21 (64 and 128 RGB) and E22 (spatial loss and anchored crop-and-resize). E01/E05/E21 include both proposals and four literature baselines; E22 adds five Hess controls. Pilot/full/extended use calibration hosts only to select method parameters. Grayscale calibration runs for E01/E02/E05/E22 or their dependents; E21 has independent color-payload calibration. Smoke is not a publishable benchmark.

`--experiment` overrides the profile's experiment selection; dependencies are added automatically. `--out results/my_run` sets the output location; `--sizes 64,128` overrides sizes. A matching output directory resumes automatically (`--resume` is accepted but unnecessary). Changed dataset/profile/sizes/default parameters require a fresh output folder. `--no-plots` skips plots; `--no-zip` skips automatic results archive. `--plot-only` and `--export-only` work on existing output directories. A completed experiment is skipped even if it recorded failures; inspect its CSV and use a new output directory to retry. Primary benchmark, E21 and diagnostics resume per case; hyperparameter/math/Pareto evaluations cache successful subevaluations; calibration resumes by completed size. Security and controlled ECC restart their current experiment if interrupted. Supplementary stages run sequentially; `--workers` parallelizes the two primary benchmarks and E21/E22. There is no hard runtime cutoff. Full and extended runs may take substantial CPU time.

Shell shortcuts: `bash run_smoke.sh`, `WORKERS=4 bash run_all.sh`, `PROFILE=extended WORKERS=4 bash run_all.sh`.

## Data and architecture

```
data/host/        13 test hosts (including Lenna)
data/host_train/   9 calibration hosts
data/watermark/    2 original grayscale watermark files
data/watermark_color/  supplied RGB logo_img.png (original RGBA bytes)
methods/          transforms, geometry, BCH, authentication, proposal, baselines
framework/        dataset, attacks, metrics, benchmark, registry, storage, reporting
experiments/      original supplementary experiments and new diagnostics
configs/          smoke, pilot, full and extended profiles
tests/            original numerical/integration validation
main.py           experiment scheduler and CLI
cli.py            standalone embed/extract with user-supplied key
```

`data_manifest.json` records per-file SHA-256 hashes. The 24 original files are unchanged; the supplied color PNG is included byte-for-byte from the RAR archive. No generated images substitute for original data. No validation split was introduced.

## Experiment registry

| ID | Experiment | Scope |
|---|---|---|
| E01 | Main comparison | Proposal + four baselines, 60 attacks + clean |
| E02 | Ablation | Proposal reference + 19 controls, same protocol |
| E03 | Capacity | Derives payload and array metadata statistics from E06 |
| E04 | Sensitivity | One-factor grid on calibration hosts |
| E05 | Pareto | Calibration-selected operating points, test results |
| E06 | Mathematical | Algebraic residuals and authentication diagnostics |
| E07 | Security | Genuine/negative trials and binomial intervals |
| E08 | Complexity | Embed/extract time summaries from E01 |
| E09 | Statistics | Host bootstrap and paired Wilcoxon/Holm from E01 |
| E10 | Synchronization | Rotation angle and search step, no-sync reference in full |
| E11 | ECC | Controlled errors, empirical exact BCH recovery |
| E12 | Carrier selection | Certified disturbance budget; eligibility, slack and distortion diagnostics |
| E13 | Combined attacks | 12 sequential stress configurations (one overlaps original protocol) |
| E14 | Image characteristics | Host entropy, gradient and variance vs E01 robustness |
| E15 | Local distortion | Spatial 16×16 block MSE, selected vs unselected |
| E16 | Authentication margin | Per-carrier post-rounding margin and pre-rounding summary |
| E17 | Metadata overhead | Actual compressed NPZ size and nominal payload ratio |
| E18 | Key sensitivity | Reuses E07 wrong-key trials |
| E19 | Failure analysis | Acceptance, selected decode failure/tag mismatch, eligibility |
| E20 | Visual comparison | Proposal examples, original/embedded/attacked/recovered PNGs; up to 3 hosts, 1 watermark, 1 size |
| E21 | Color watermark | Same five methods, RGB 64² and 128², same 60 attacks + clean; separate calibration and negative controls |

E02 reuses the proposal reference from E01. At full scale E01 and E02 together report 118,950 rows (25 reported configurations per host/watermark/size/condition, including the reused proposal), or 114,192 unique trials. E21 adds 7,930 planned rows at full scale. The literal Luo baseline remains in E01; a corrected sign-invariant, fixed-carrier Luo adaptation appears separately in E02. `v4_reference` compares fixed-plane V4-style recovery at matched parameters; `fixed_plane`, `no_compensation`, and `no_erasure` are V5-specific controls. Older carrier ablations retain their fixed-plane implementation and should be interpreted within that family. `original_version` is a historical-style control, not a bit-identical replay of an old release. E11 includes code-level error-and-erasure boundary tests; E08 measures elapsed time, not peak memory. The certificate concerns a bounded spectral-norm perturbation of an aligned floating-point carrier, not arbitrary image attacks. Content binding is perceptual, not exact pixel integrity.

## Reproducibility and outputs

The original standard attack registry is preserved. A stable case-specific SHA-256 seed derived from host, watermark, size and attack is now used across all competing methods, replacing a single repeated noise seed in the previous implementation. This changes noise realizations and may change numerical results; rerun comparisons rather than mix old and new outputs. This revision changes the proposal and metadata format; the uncalibrated smoke defaults remain unchanged. Old results and metadata are not compatible; use a fresh output folder. Calibration and test data remain separate. Undefined authentication metrics are missing, not zero. `authorized_nc` is recorded only on accepted authentication in the benchmark. Diagnostic recovered images can be written for rejected trials and are not authenticated output.

Every run creates `protocol.json`, `environment.json`, `locked_config.json`, `execution_summary.csv`, per-experiment raw/summary CSVs and completion/checkpoint files. Main case failures are explicitly recorded; a failed case is not included in the successful aggregate. Inspect coverage and failures before reporting. Basic PDF/PNG plots and booktabs LaTeX summary tables are created when numeric columns support them; these are automatic diagnostic plots, not hand-curated manuscript figures. Results are archived as `<output>_results.zip`. No fabricated or precomputed research results are shipped.

## Standalone watermarking

```bash
export WATERMARK_KEY_HEX=$(python -c 'import secrets;print(secrets.token_hex(32))')
python cli.py embed --image data/host/athens.bmp --watermark data/watermark/wm.png --metadata meta.npz --output watermarked.png --size 64
python cli.py extract --image watermarked.png --metadata meta.npz --output recovered.png
```

Retain the same secret key and metadata for extraction. The benchmark's fixed public key is for reproducibility only.

Color example (the output is RGB; the authenticated record carries the layout):

```bash
python cli.py embed --image data/host/athens.bmp --watermark data/watermark_color/logo_img.png --color --size 64 --metadata color_meta.npz --output color_marked.png
python cli.py extract --image color_marked.png --metadata color_meta.npz --output color_recovered.png
python main.py --profile smoke --experiment E21 --out results/color_smoke
python main.py --profile full --experiment E21 --out results/color_full
```

E21 uses the same RGB packing for every method; those are adaptations, not claims of native published color schemes. `color_trials.csv`, `color_summary.csv`, `color_negative_controls.csv`, separate locked settings, and color examples are exported. The smoke profile is uncalibrated and not evidence of full performance.
