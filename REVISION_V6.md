# V6: distributed IWT–Hess–SVD (second proposal)

## Scope and migration

This patch is relative to `yen_iwt-main(7).zip` (commit `b4f364c91a1b73259031e26d529c386faa445158`). Copy the files into the repository root, overwriting the same paths. Dataset and the original V5 mathematical implementation (`methods/proposed.py`, `methods/transforms.py`, `methods/authentication.py`, `methods/adaptive.py`, baseline implementations) are untouched. The experiment protocol and fingerprint change; use a new results directory. Existing results remain historical and must not be silently mixed with new rows. No dataset download or new package is required.

Method IDs: `proposed` is V5; `proposed_hess` is the new V6 proposal. The four paper-derived baselines are unchanged. E01 and E21 include both proposals; E05 and E09 include the new method; E02 and other original V5-specific diagnostics retain their original scope. E22 compares both proposals, four baselines and five new controls. The old 61-condition protocol remains unchanged. Full E22 has 51 conditions (clean + 50 spatial attacks); the 22-experiment extended plan has 28,548 E01 rows, 95,160 E02 rows including the reused V5, 9,516 E21 rows, and 43,758 E22 rows. Calibration and other diagnostics add more work.

## Mathematics and novelty

A top-left S11 block is a **spectral** coordinate block, not the top-left image rectangle. A spatial crop need not erase the entire old spectral watermark. V6 instead deliberately makes spatial support explicit: partition the 512x512 luminance into four 256x256 tiles and embed a full watermark in each. Use integer Haar lifting on each tile; each band is 128x128. For n=64 or 128, use LH/HL/HH; for n=256, use all four bands so that no payload samples are dropped. The original chrominance is retained. Each tile has independent keyed Arnold/interleaving/sign modulation. Interleaving repeats every payload sample across selected coefficient positions where capacity permits. This is a repetition/spread construction, not an additional BCH code on grayscale payload values. BCH protects the authentication tags.

For each selected host band A, compute A=Q H Q^T and H=U diag(s) V^T (V here denotes the stored right-transposed SVD factor). Orthogonal Hessenberg similarity by itself preserves singular values, so merely inserting it before conventional SVD is not a distinct contribution. Instead use a bounded nonuniform structural weight G: 1.15 below the first subdiagonal and 0.85 elsewhere, normalized to unit RMS. Let X be the keyed signed centered payload coefficient matrix, and a a bounded strength based on singular-value RMS. The modification is

    A' = A + a Q [G elementwise (U X V)] Q^T.

Before rounding, the inverse using the original band is

    Xhat = U^T [(Q^T (A' - A) Q) elementwise_div G] V^T / a.

The floating-point operator is invertible, since Q,U,V are orthogonal and all gains are positive. It does not prove stability under arbitrary attacks. Quantization, clipping, color rounding, and authentication interference affect actual results. A cached basis derived from the exact original reference coefficients avoids repeated SVD computation; no watermark is cached. Hessenberg is explicitly ablated by replacing Q with identity, H with A, and G with ones. The code does not assert that this structural weighting is theoretically optimal or necessarily better empirically.

Each tile embeds a separate HMAC-SHA256 128-bit tag protected by BCH(255,131) with 128 data bits used, using the six-plane minimum-cost Givens planner on its one-level DWT LL band. The global control uses the original two-level carrier geometry. The signed manifest includes the hash of the original luminance, method, payload shape/layout, record, settings, and all carrier IDs. No watermark, watermark factors, expected tag or key is stored. A tile must pass the local perceptual-content check and HMAC verification before its estimate enters the authorized reconstruction. Observed missing carriers are treated as erasures; when erasures exist no hard decoding of missing samples is allowed. Partial tiles can contribute with bounded inverse-support rescaling, but missing reference fill never enters authentication. One verified tile can authorize a watermark estimate: this is **local evidence**, not exact integrity of the whole image, not proof that all reconstructed watermark values are authentic, and not a confidentiality or transplant-resistance proof. A transplanted genuine region can remain valid locally. Do not describe it as whole-image cryptographic authentication or blind watermarking.

Metadata uses the original uint8 luminance (256 KiB) plus carrier positions and a manifest, compressed to NPZ. The original host reference must be trusted/available. Actual NPZ and raw array sizes are exported. Do not claim equal auxiliary information between methods; V6 uses a full-resolution reference while V5 uses a thumbnail plus spectral matrices. Reproduction across different LAPACK versions can vary because singular-vector bases can differ for degenerate singular values. Use the same numerical environment for embedding and extraction.

## Spatial crop experiment

- `cornerloss_{tl,tr,bl,br,center}_{10,20,25,30,50}`: delete a square of the named fraction of canvas area (within rounding) and replace with black; all other coordinates stay fixed. `cornerloss_tl_25` removes exactly the entire upper-left 256x256 tile.
- `windowcrop_{tl,tr,bl,br,center}_{10,20,25,30,50}`: retain a square covering 1-p of the original area anchored opposite the named deleted corner (or centered), then resize to 512x512. The loss is a rectangular window crop plus resampling, not the same as a missing region. All methods receive identical attack definitions and deterministic case seeds. No true crop coordinates or attack labels are provided to V6's detector; reference-based bounded affine/scale-window alignment is heuristic. These are resized rectangular crops; native variable-size images are not supported by the CLI.
- E22 smoke: clean, top-left and bottom-right 25% deletion, top-left 50% deletion, top-left and center 25% window crop. Full E22: clean plus all 50 conditions.
- Ablations: `hess_global` (no spatial partition), `distributed_no_hess` (no Hess structural operator), `distributed_no_redundancy` (one local copy at top-left, same local strength; total distortion is not matched), `distributed_uniform_fusion`, `distributed_fixed_alpha`. All use the locked V6 configuration. The HMAC manifest is variant-specific, so embedded tag bits can differ; this is not a bit-identical matched-tag ablation. V6 uses four tags/1020 carriers versus V5's one tag/255 carriers. Compare actual overhead and PSNR, not just nominal payload.

## Calibration and results

The new method has its own five-strength train-only grid, maximizing authorized joint success subject to mean PSNR >=45, SSIM >=.98 and clean authentication, with explicit infeasible fallback and candidate coverage. No test result is removed for low PSNR, NC, rejection, or embedding errors. E22 reports all rows and planned-denominator ASR/JSR; `authorized_nc` is the actual released estimate, not the unconditional diagnostic estimate. E01 export adds `hess_authentication_summary.csv`; E21 uses the same packed RGB payload convention as V5. Existing V5 authentication reports remain separate. The new method's high-frequency spreading is particularly sensitive to strong noise, resampling and rotation; report these failures honestly. A fixed-canvas deletion of one tile can preserve three full copies, whereas crop-and-resize changes even remaining samples. No claim of universal robustness is justified.

## Commands

```bash
python main.py --validate
python -m tests.validate_hess --data data --full
python main.py --profile smoke --experiment E01,E22 --out results/v6_smoke --workers 2
python main.py --profile extended --experiment E01,E21,E22 --out results/v6_comparison --workers 4
python main.py --profile extended --dry-run
```

The full calibration, E01–E22, and a 12-hour Kaggle runtime are not certified by these checks. This is CPU-only; E22 adds 43,758 rows in the full profile. Resume uses a matching protocol/output folder.

Standalone CLI:

```bash
# Set your own secret; example generates a fresh key for this shell session.
export WATERMARK_KEY_HEX="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python cli.py embed --method proposed_hess --image data/host/athens.bmp --watermark data/watermark/wm.png --size 64 --metadata hess_meta.npz --output watermarked.png
python cli.py extract --method proposed_hess --image watermarked.png --metadata hess_meta.npz --output recovered.png
```

Retain the same secret for extraction. `--method proposed` is the existing default. Use PNG or BMP for clean output.
