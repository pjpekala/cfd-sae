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

## Phase 2 — Remaining paper analyses (to do after Phase 1)

These are not silent bugs in the existing four stages, but are needed to
reproduce the paper's experimental section. Implement after Phase 1 lands.

- [ ] Global vs time-local Top-K saliency (§4.4): per-snapshot scores
      `s_d(t)` alongside pooled global scores `s_d^G`.
- [ ] Jaccard similarity `J(t)` between global and time-local Top-K sets (§5.1,
      Eq. 8) and plotting.
- [ ] Mesh-space visualization of aggregated latent activity: top-η nodes from
      `a_{i,t} = Σ_{d∈K} z_{i,t}^{(d)}` (§4.5, §5.2) at multiple budgets η.
- [ ] Mesh-space visualization of individual latent activities (§5.3):
      per-dimension top-η node footprints across snapshots.
- [ ] Vortex-alignment evaluation (§5.4, Table 2): top-10% vorticity ground
      truth (Holmén et al. method), precision/recall/F1/Jaccard over time for
      SAE variance/mean-abs/entropy vs embedding-norm, PCA, and random
      baselines.
- [ ] Optional: reuse/verify `scripts/vortex_eval.py` / `scripts/mesh_viz.py`
      from `orx/*` branches if correct, rather than reimplementing.
