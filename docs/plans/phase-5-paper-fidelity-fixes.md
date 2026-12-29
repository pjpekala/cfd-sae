# Phase 5 — Paper-Fidelity Bug Fixes (and Phase 2 Analyses)

Branch: `fix/paper-fidelity-pipeline`

Reference paper: Hu & Liu, *Interpreting CFD Surrogates through Sparse
Autoencoders*, arXiv:2507.16069 (IJCAI 2025 XAI workshop).

This document records the bug-fix scope agreed after auditing `main` against
sections 3–4 of the paper. Phase 1 covers correctness and strict paper
fidelity; Phase 2 records the remaining paper analyses to implement afterward.

---

## Phase 1 — Correctness and paper fidelity (implemented)

### Data (`src/data/cylinder_flow.py`)

- [x] `compute_stats`: fix Welford velocity counts (previously shared across both
      velocity components) and replace per-element Python loops with a
      vectorized per-example batch update; verify against brute-force numpy.
- [x] History frames: default to 6 (original MeshGraphNet config), pad short
      prefixes by repeating the first frame so feature width is constant, and
      normalize *all* velocity-history columns.
- [x] Provide a lightweight, cached TFRecord record index (offset/length +
      frame count per example) so training can stream examples with bounded
      memory instead of loading the entire train split into RAM.

### MGN model (`src/models/mgn.py`)

- [x] Config-driven message-passing depth (paper: 9); default `mlp_layers=3`
      (two hidden layers + output, as stated in §4.2) with LayerNorm.
- [x] MLP encoders (§3.1 Eq. 1) and MLP decoder heads (`g_n`, §3.1).
- [x] Proper per-step edge update with residual (`h_edge += edge_mlp(...)`),
      feeding the updated edges into the node update (§3.1 Eq. 2).
- [x] Loss exactly matches Eq. 3: mean over nodes of `||Δv||² + Δp²` (velocity
      no longer divided by 2 relative to pressure).

### MGN training (`scripts/train_mgn.py`)

- [x] Remove hard-coded 15 message-passing steps; build model from config and
      save `model_config` in every checkpoint (validated on load/extract).
- [x] Resume bookkeeping: explicit `next_epoch` / `next_sample_idx`, LR computed
      deterministically from absolute `global_step` (no fresh-scheduler reset),
      restore/save RNG state, correct `--max-steps` as a global step cap.
- [x] Validation loss on a fixed sample of the `valid` split; save `best.pt`
      only on validation improvement; final save must not overwrite `best.pt`;
      validate at end of each epoch (and configurable sample budget).
- [x] Stream examples lazily via the record index (LRU/single-example cache),
      shuffle example order per epoch deterministically from `seed + epoch`.
- [x] Seed everything (`set_seed`) and make resume with unchanged config
      continue identically.
- [x] Seed noise injected into all velocity-history columns (not just the
      first 2).

### SAE model and training (`src/models/sae.py`, `scripts/train_sae.py`)

- [x] Add paper's shared centering bias `b_dec` (Eq. 4/5):
      `z = ReLU((h - b_dec) W_enc + b_enc)`, `h_hat = z W_dec + b_dec`.
- [x] Loss matches Eq. 6 literally: per-sample squared-L2 reconstruction norm
      + `λ *` per-sample L1 norm, averaged over the batch (effective λ now
      matches the paper; previously 8× weaker).
- [x] Train on raw frozen embeddings (remove undocumented z-score
      normalization); initialize `b_dec` from the train-subset mean.
- [x] Fix row-level batching: shuffle files + rows, cover every row once per
      epoch, carry leftovers across blocks (previously discarded ~95%+ of rows).
- [x] Seed RNG (`set_seed`).
- [x] `--no-val` must use all files for training and allow `--val-frac 0`.
- [x] Honor `--mgn-run` for embedding lookup.
- [x] Infer/reload SAE dimensions from checkpoint (`expansion`, `input_dim`);
      tolerant loader for pre-`b_dec` checkpoints.
- [x] Checkpoint early-stopping state (`best_val`, patience counter,
      `next_epoch`/`next_batch_idx`, RNG) for faithful resume.
- [x] Hardware presets: SAE batch size 128 (paper) on all presets; keep
      macbook batch size configurable if needed via CLI override.
- [x] Remove stale `embedding_stats.npz` dependency.

### Embedding extraction (`scripts/extract_embeddings.py`)

- [x] Construct MGN from checkpoint's saved `model_config` (history frames,
      depth, dims) rather than current hardware preset; use matching
      `history_frames` in `build_sample`.

### Analysis (`scripts/analyze.py`)

- [x] Fix latent-count confusion: use SAE code width (`n_latents`, e.g. 1024),
      not embedding input dim (128), for entropy/histograms/top-K/reporting.
- [x] Fix entropy: compute per-latent global bin edges (two-pass over codes) so
      histograms are comparable across batches; report both `input_dim` and
      `hidden_dim`.
- [x] Remove input z-score normalization (match raw embeddings).
- [x] Honor `--mgn-run`; load SAE via checkpoint-derived config.
- [x] Keep notebook helpers `load_all_codes_batch` /
      `compute_salient_scores_incremental` working (fixed signatures/behavior).

### Runs, config, resume (`src/config.py`, `src/env.py`)

- [x] Stage-scoped config snapshots and metadata (`runs/<run>/<stage>/...`)
      while keeping top-level copies for documentation compatibility.
- [x] Resume compatibility checks compare only architecture/data-critical keys
      (e.g. MGN dims/depth/history; SAE expansion/λ), not `epochs`, patience,
      batch size, etc.
- [x] Stage-scoped TensorBoard directories (`runs/<run>/tb/<stage>`).

### Tests / verification

- [x] Unit tests (`tests/`, stdlib `unittest`): stats vs brute force, history
      features/normalization, record index round-trip, MGN loss/shapes/edge
      update, SAE loss/b_dec/decoder norm, row batching coverage/shuffle, analysis
      scores vs brute force.
- [x] Synthetic end-to-end smoke: tiny TFRecord dataset →
      `train_mgn` → `extract_embeddings` → `train_sae` → `analyze`; verify
      artifacts, latent count = expansion × input_dim, resume continuation.
- [x] `ruff check` clean on changed files.

---

## Phase 2 — Paper experimental analyses (implemented)

These are not silent bugs in the existing four stages, but are needed to
reproduce the paper's experimental section. Implemented on top of the Phase 1
raw-embedding pipeline; all scripts accept `--hardware`, `--run-name`,
`--base-dir`, and `--mgn-run` and write stage-scoped metadata.

### Shared streaming analysis (`src/analysis.py`)

- [x] Added shared streaming helpers over raw frozen embeddings (no external
      normalizer; SAE `b_dec` handles centering): embedding discovery/indexing,
      bounded-row encoding, global Table-1 scores, per-snapshot scores,
      Top-K/eta selection, Jaccard/overlap metrics, mesh vorticity, selective
      TFRecord example loading, and PCA baseline fitting.
- [x] Kept `scripts/analyze.py` notebook helpers (`load_all_codes_batch`,
      `compute_salient_scores_incremental`, `load_normalizer` no-op shim)
      compatible with the new architecture.

### Global vs time-local Top-K and Jaccard (`scripts/temporal_analysis.py`)

- [x] Global Top-K per metric from `runs/<run>/analysis.json` (streaming
      fallback when absent or split mismatch) and per-snapshot scores
      `s_d(t) = g({z_{i,t}^{(d)}}_i)` (§4.4).
- [x] Jaccard similarity `J(t) = |K^G ∩ K_t^T| / |K^G ∪ K_t^T|` (Eq. 8),
      averaged over snapshots, saved with per-snapshot score arrays and
      Figure-1-style plot `runs/<run>/figures/fig1_jaccard_k<K>_ex<example>.png`.

### Mesh-space visualization (`scripts/mesh_viz.py`)

- [x] Aggregated latent activity (§4.5, §5.2): top-η nodes from
      `a_{i,t} = Σ_{d∈K^G} z_{i,t}^{(d)}` at paper budgets η = 20/85/300 across
      snapshots; writes `fig2_<metric>_topK<K>_ex<example>.png`.
- [x] Individual latent footprints (§5.3): three representative dimensions from
      the mean-absolute Top-10 across snapshots at η = 100; writes
      `fig3_meanabs_eta<eta>_ex<example>.png`. Only requested frames are held
      in memory.
- [x] Added mesh top-η panel helper and Jaccard plot helper in
      `src/visualize.py`.

### Vortex-alignment evaluation (`scripts/vortex_eval.py`)

- [x] Top-10% nodal vorticity ground truth using exact linear-triangle curl on
      signed area with area-weighted nodal averaging (orientation-invariant),
      matching the paper's mesh-gradient/curl protocol (§5.4).
- [x] Precision/recall/F1/Jaccard over time for SAE variance / mean-abs /
      entropy aggregated activations vs embedding-norm, PCA
      (`m = floor(K / κ)`, centered basis), and seeded random baselines.
- [x] Outputs `runs/<run>/vortex_eval.json` with means/std and optional
      multi-example aggregation.

### Tests / verification

- [x] Unit tests (`tests/test_phase2_analysis.py`): snapshot scores vs
      brute force, Jaccard/overlap, top-eta tie handling, streaming vs
      incremental global scores, `analysis.json` reuse/fallback, vorticity
      solid-body rotation/orientation invariance, PCA axis recovery, visual
      helper rendering.
- [x] Synthetic Phase 2 end-to-end smoke on the local smoke run:
      `analyze` → `temporal_analysis` → `mesh_viz` → `vortex_eval` produced
      JSON/NPZ/PNG artifacts and stage-scoped config/metadata.
- [x] `ruff check` clean on changed files.
