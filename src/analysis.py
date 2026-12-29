"""Streaming analysis helpers for arXiv:2507.16069 §4-§5.

The full test split can contain tens of thousands of per-frame embedding
files (each ``[N, d_in]``), and the SAE code width is ``kappa * d_in``.  The
helpers below stream files in bounded groups and encode in bounded row chunks
so SAE codes are never concatenated globally.

All functions operate on the raw frozen MGN embeddings ``h`` -- centering is
handled by the SAE's shared ``b_dec`` parameter (paper Eq. 4/5), so there is
no external z-score normalizer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.data.cylinder_flow import split_reader

METRICS: tuple[str, ...] = ("variance", "mean_abs", "entropy")
DEFAULT_ENTROPY_BINS = 50


# ---------------------------------------------------------------------------
# Embedding file discovery and encoding
# ---------------------------------------------------------------------------


def embedding_paths(embed_dir: Path, split: str) -> list[Path]:
    """Sorted ``ex*_fr*.npy`` files under ``embed_dir / split``."""
    d = Path(embed_dir) / split
    if not d.exists():
        raise FileNotFoundError(f"No embeddings at {d}.")
    paths = sorted(d.glob("ex*_fr*.npy"))
    if not paths:
        raise FileNotFoundError(f"No embedding files (ex*_fr*.npy) in {d}.")
    return paths


def parse_embedding_path(path: Path) -> tuple[int, int]:
    """Return ``(example_idx, frame_idx)`` parsed from ``exNNNNN_frMMMM.npy``."""
    stem = path.stem
    parts = stem.split("_")
    if len(parts) != 2 or not parts[0].startswith("ex") or not parts[1].startswith("fr"):
        raise ValueError(f"Unexpected embedding filename: {path.name}")
    return int(parts[0][2:]), int(parts[1][2:])


def file_index_map(embed_dir: Path, split: str) -> list[tuple[Path, int, int]]:
    """``[(path, example_idx, frame_idx), ...]`` sorted by path."""
    out = []
    for p in sorted((Path(embed_dir) / split).glob("ex*_fr*.npy")):
        ex, fr = parse_embedding_path(p)
        out.append((p, ex, fr))
    return out


def model_device(model, fallback: str = "cpu") -> str:
    """Device string of a model's parameters."""
    try:
        return str(next(model.parameters()).device)
    except (StopIteration, AttributeError):  # pragma: no cover
        return fallback


def encode_arrays(
    sae,
    arr: np.ndarray,
    device: str | None = None,
    row_chunk: int = 32768,
) -> np.ndarray:
    """Encode raw embedding rows ``[R, d_in]`` to SAE codes ``[R, hidden]``."""
    import torch

    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding array, got shape {a.shape}")
    dev = device or model_device(sae)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, a.shape[0], max(int(row_chunk), 1)):
            x = torch.as_tensor(a[start : start + row_chunk], dtype=torch.float32, device=dev)
            z = sae.encode(x)
            chunks.append(z.detach().cpu().numpy().astype(np.float32, copy=False))
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# Table-1 saliency scores
# ---------------------------------------------------------------------------


def _hist_counts(
    z: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Per-latent histogram counts ``[hidden, n_bins]`` for fixed bin ranges.

    Vectorized over latents: bin index for each activation is computed with
    that latent's ``[lo[d], hi[d]]`` range, offset by ``d * n_bins`` and
    reduced with ``np.bincount``.
    """
    if n_bins < 1:
        raise ValueError(f"entropy bins must be >= 1, got {n_bins}")
    n_latents = z.shape[1]
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    width = (hi - lo) / n_bins
    width = np.where(width > 0.0, width, 1.0)
    zf = np.asarray(z, dtype=np.float64)
    idx = np.floor((zf - lo[None, :]) / width[None, :]).astype(np.int64)
    idx = np.clip(idx, 0, n_bins - 1)
    # Constant latents (hi <= lo) must contribute zero entropy; zero them out.
    dead = hi <= lo
    if np.any(dead):
        idx[:, dead] = 0
    offsets = (np.arange(n_latents, dtype=np.int64) * n_bins)[None, :]
    flat = (idx + offsets).ravel()
    counts = np.bincount(flat, minlength=n_latents * n_bins).reshape(n_latents, n_bins)
    if np.any(dead):
        counts[dead, :] = 0
    return counts.astype(np.int64, copy=False)


def _entropy_from_counts(counts: np.ndarray, n_samples: int) -> np.ndarray:
    if n_samples <= 0:
        raise ValueError("No samples for entropy.")
    p = counts.astype(np.float64) / float(n_samples)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, -(p * np.log(p)), 0.0)
    return terms.sum(axis=1)


def compute_salient_scores_incremental(
    code_batches: Sequence[np.ndarray],
    entropy_bins: int = DEFAULT_ENTROPY_BINS,
    bins: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute the three Table-1 scores from precomputed code batches.

    Entropy uses per-latent global bin edges (``min..max`` across all batches)
    so histograms stay comparable across batches.  ``bins`` is an alias for
    ``entropy_bins`` kept for notebook compatibility.
    """
    if not code_batches:
        raise ValueError("code_batches is empty")
    n_bins = int(bins if bins is not None else entropy_bins)
    if n_bins < 1:
        raise ValueError(f"entropy bins must be >= 1, got {n_bins}")
    n_latents = int(code_batches[0].shape[1])
    n_samples = 0
    sum_z = np.zeros(n_latents, dtype=np.float64)
    sum_z_sq = np.zeros(n_latents, dtype=np.float64)
    sum_abs = np.zeros(n_latents, dtype=np.float64)
    z_min = np.full(n_latents, np.inf, dtype=np.float64)
    z_max = np.full(n_latents, -np.inf, dtype=np.float64)

    for z_batch in code_batches:
        zb = np.asarray(z_batch, dtype=np.float64)
        n_samples += zb.shape[0]
        sum_z += zb.sum(axis=0)
        sum_z_sq += (zb**2).sum(axis=0)
        sum_abs += np.abs(zb).sum(axis=0)
        z_min = np.minimum(z_min, zb.min(axis=0))
        z_max = np.maximum(z_max, zb.max(axis=0))

    if n_samples == 0:
        raise ValueError("No samples in code_batches")

    variance = sum_z_sq / n_samples - (sum_z / n_samples) ** 2
    mean_abs = sum_abs / n_samples

    hist_accum = np.zeros((n_latents, n_bins), dtype=np.int64)
    for z_batch in code_batches:
        hist_accum += _hist_counts(z_batch, z_min, z_max, n_bins)
    entropy = _entropy_from_counts(hist_accum, n_samples)
    return {"variance": variance, "mean_abs": mean_abs, "entropy": entropy}


def compute_snapshot_scores(
    z: np.ndarray,
    entropy_bins: int = DEFAULT_ENTROPY_BINS,
) -> dict[str, np.ndarray]:
    """Per-snapshot Table-1 scores ``s_d(t) = g({z_{i,t}^{(d)}}_i)`` (§4.4).

    ``z`` is the SAE code matrix ``[N, hidden]`` for one snapshot.  Variance
    and mean-absolute are computed over the mesh nodes; entropy uses
    per-latent local bin edges spanning that snapshot's min/max.
    """
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D codes, got shape {z.shape}")
    if entropy_bins < 1:
        raise ValueError(f"entropy bins must be >= 1, got {entropy_bins}")
    zf = z.astype(np.float64, copy=False)
    n_nodes = zf.shape[0]
    variance = zf.var(axis=0)
    mean_abs = np.abs(zf).mean(axis=0)
    lo = zf.min(axis=0)
    hi = zf.max(axis=0)
    counts = _hist_counts(zf, lo, hi, entropy_bins)
    entropy = _entropy_from_counts(counts, n_nodes)
    return {"variance": variance, "mean_abs": mean_abs, "entropy": entropy}


def streaming_salient_scores(
    paths: Sequence[Path],
    sae,
    entropy_bins: int = DEFAULT_ENTROPY_BINS,
    group_files: int = 100,
    max_files: int | None = None,
    progress_every: int | None = None,
    row_chunk: int = 16384,
    compute_recon: bool = True,
) -> dict[str, np.ndarray | float | int]:
    """Two-pass streaming Table-1 scores over embedding files.

    Pass 1 accumulates variance/mean-abs moments, per-latent min/max, and
    (optionally) reconstruction diagnostics.  Pass 2 re-encodes with fixed
    per-latent bin edges to accumulate globally consistent entropy
    histograms.  Inputs are raw embeddings (no external normalization).
    """
    import torch

    used = list(paths[:max_files]) if max_files is not None else list(paths)
    if not used:
        raise RuntimeError("streaming_salient_scores: no embedding files were given")
    group_files = max(int(group_files), 1)
    row_chunk = max(int(row_chunk), 1)
    device = model_device(sae)

    n_latents: int | None = None
    input_dim: int | None = None
    n_rows = 0
    sum_z: np.ndarray | None = None
    sum_z_sq: np.ndarray | None = None
    sum_abs: np.ndarray | None = None
    z_min: np.ndarray | None = None
    z_max: np.ndarray | None = None
    inactive_num = 0
    recon_sq_sum = 0.0

    # ---------------- pass 1: moments, min/max, recon diagnostics ----------------
    for g, start in enumerate(range(0, len(used), group_files)):
        if progress_every and g % progress_every == 0:
            print(f"  [scores pass1] {start}/{len(used)} files", file=sys.stderr)
        group = used[start : start + group_files]
        arrs = [np.load(p).astype(np.float32, copy=False) for p in group]
        x_all = np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]
        del arrs
        if x_all.ndim != 2:
            raise ValueError(f"Embedding file has shape {x_all.shape}, expected 2-D")
        if input_dim is None:
            input_dim = int(x_all.shape[1])
        elif int(x_all.shape[1]) != input_dim:
            raise ValueError(f"Inconsistent embedding width: {x_all.shape[1]} != {input_dim}")

        for rs in range(0, x_all.shape[0], row_chunk):
            x_np = x_all[rs : rs + row_chunk]
            x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
            with torch.no_grad():
                z_t = sae.encode(x)
                if n_latents is None:
                    n_latents = int(z_t.shape[1])
                    sum_z = np.zeros(n_latents, dtype=np.float64)
                    sum_z_sq = np.zeros(n_latents, dtype=np.float64)
                    sum_abs = np.zeros(n_latents, dtype=np.float64)
                    z_min = np.full(n_latents, np.inf, dtype=np.float64)
                    z_max = np.full(n_latents, -np.inf, dtype=np.float64)
                z_np = z_t.detach().cpu().numpy().astype(np.float64, copy=False)
                if compute_recon:
                    recon = sae.decode(z_t)
                    diff = recon - x
                    recon_sq_sum += float((diff * diff).sum().item())
            m = z_np.shape[0]
            n_rows += m
            sum_z += z_np.sum(axis=0)
            sum_z_sq += (z_np**2).sum(axis=0)
            sum_abs += np.abs(z_np).sum(axis=0)
            inactive_num += int((np.abs(z_np) < 1e-3).sum())
            np.minimum(z_min, z_np.min(axis=0), out=z_min)
            np.maximum(z_max, z_np.max(axis=0), out=z_max)
            del x, z_t, z_np
        del x_all

    if n_latents is None or n_rows == 0 or sum_z is None:
        raise RuntimeError("streaming_salient_scores: no rows encoded")

    variance = sum_z_sq / n_rows - (sum_z / n_rows) ** 2
    mean_abs = sum_abs / n_rows

    # ---------------- pass 2: fixed-edge entropy histograms ----------------
    hist_accum = np.zeros((n_latents, entropy_bins), dtype=np.int64)
    for g, start in enumerate(range(0, len(used), group_files)):
        if progress_every and g % progress_every == 0:
            print(f"  [scores pass2] {start}/{len(used)} files", file=sys.stderr)
        group = used[start : start + group_files]
        arrs = [np.load(p).astype(np.float32, copy=False) for p in group]
        x_all = np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]
        del arrs
        for rs in range(0, x_all.shape[0], row_chunk):
            x = torch.as_tensor(
                x_all[rs : rs + row_chunk], dtype=torch.float32, device=device
            )
            with torch.no_grad():
                z_t = sae.encode(x)
            z_np = z_t.detach().cpu().numpy()
            hist_accum += _hist_counts(z_np, z_min, z_max, entropy_bins)
            del x, z_t, z_np
        del x_all

    entropy = _entropy_from_counts(hist_accum, n_rows)
    out: dict[str, np.ndarray | float | int] = {
        "variance": variance,
        "mean_abs": mean_abs,
        "entropy": entropy,
        "n_rows": int(n_rows),
        "n_latents": int(n_latents),
        "input_dim": int(input_dim or 0),
        "mean_l1": float(np.mean(mean_abs)),
        "frac_inactive": float(inactive_num / float(n_rows * n_latents)),
    }
    if compute_recon:
        out["recon_mse"] = float(recon_sq_sum / float(n_rows * max(int(input_dim or 0), 1)))
    return out


def top_dims(scores: Mapping[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    """Top-``k`` latent indices (descending score, deterministic ties)."""
    k = max(int(k), 0)
    return {
        name: np.argsort(-np.asarray(s, dtype=np.float64), kind="stable")[:k]
        for name, s in scores.items()
        if name in METRICS and isinstance(s, np.ndarray)
    }


def load_top_dims_from_analysis(analysis_json: Path) -> dict[str, list[int]]:
    """Read ``top_k_latents`` written by ``scripts/analyze.py``."""
    path = Path(analysis_json)
    if not path.exists():
        return {}
    blob = json.loads(path.read_text())
    return dict(blob.get("top_k_latents", {}))


def load_or_compute_global_top_k(
    paths: Sequence[Path],
    sae,
    metrics: Sequence[str],
    k: int,
    analysis_path: Path | None = None,
    split: str | None = None,
    entropy_bins: int = DEFAULT_ENTROPY_BINS,
    group_files: int = 100,
    max_files: int | None = None,
    progress_every: int | None = None,
) -> dict[str, np.ndarray]:
    """Global Top-``k`` dims from ``analysis.json`` or streaming fallback."""
    dims: dict[str, np.ndarray] = {}
    if analysis_path is not None and Path(analysis_path).exists():
        blob = json.loads(Path(analysis_path).read_text())
        split_ok = split is None or blob.get("split") == split
        stored = blob.get("top_k_latents", {})
        if split_ok:
            for m in metrics:
                vals = stored.get(m)
                if vals is not None and len(vals) >= k:
                    dims[m] = np.asarray(vals[:k], dtype=np.int64)
    missing = [m for m in metrics if m not in dims]
    if missing:
        scores = streaming_salient_scores(
            paths,
            sae,
            entropy_bins=entropy_bins,
            group_files=group_files,
            max_files=max_files,
            progress_every=progress_every,
        )
        ranked = top_dims(scores, k)
        for m in missing:
            dims[m] = np.asarray(ranked[m], dtype=np.int64)
    return dims


# ---------------------------------------------------------------------------
# Jaccard / top-eta set selection
# ---------------------------------------------------------------------------


def jaccard_index(a: Sequence[int], b: Sequence[int]) -> float:
    """Jaccard similarity ``|A ∩ B| / |A ∪ B|`` (Eq. 8)."""
    sa = set(int(i) for i in a)
    sb = set(int(i) for i in b)
    union = sa | sb
    if not union:
        return 1.0
    return len(sa & sb) / len(union)


def select_top_eta(scores: np.ndarray, eta: int) -> np.ndarray:
    """Indices of the ``eta`` highest-scoring nodes (stable descending)."""
    scores = np.asarray(scores)
    eta = max(0, min(int(eta), scores.shape[0]))
    if eta == 0:
        return np.empty((0,), dtype=np.int64)
    return np.argsort(-scores, kind="stable")[:eta].astype(np.int64)


def overlap_metrics(pred_idx: Sequence[int], gt_idx: Sequence[int]) -> dict[str, float]:
    """Precision / recall / F1 / Jaccard for top-eta vs ground-truth masks."""
    pred = set(int(i) for i in pred_idx)
    gt = set(int(i) for i in gt_idx)
    inter = len(pred & gt)
    precision = inter / len(pred) if pred else 0.0
    recall = inter / len(gt) if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    union = len(pred | gt)
    jac = inter / union if union else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "jaccard": jac}


# ---------------------------------------------------------------------------
# Physics: 2D vorticity on the triangular mesh (Table 2)
# ---------------------------------------------------------------------------


def cell_areas(mesh_pos: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Triangle areas ``[C]`` via the 2-D cross product."""
    p0 = mesh_pos[cells[:, 0]]
    p1 = mesh_pos[cells[:, 1]]
    p2 = mesh_pos[cells[:, 2]]
    return np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    ) / 2.0


def node_vorticity(mesh_pos: np.ndarray, cells: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Nodal vorticity magnitude ``|d v_y/dx - d v_x/dy|`` for a 2-D mesh.

    Cell derivatives use the exact linear-triangle gradient on signed area so
    triangle orientation does not flip the curl sign.  Nodal values are
    area-weighted averages of incident cell curls (Green-Gauss reconstruction),
    following the Holmen et al. (2012) mesh-gradient treatment of vorticity.
    """
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 3:
        raise ValueError(f"cells must be [C, 3], got {cells.shape}")
    if vel.shape[1] != 2:
        raise ValueError(f"vel must be [N, 2], got {vel.shape}")

    i0, i1, i2 = cells[:, 0], cells[:, 1], cells[:, 2]
    x0, y0 = mesh_pos[i0, 0], mesh_pos[i0, 1]
    x1, y1 = mesh_pos[i1, 0], mesh_pos[i1, 1]
    x2, y2 = mesh_pos[i2, 0], mesh_pos[i2, 1]
    area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)  # signed 2*area
    degenerate = np.abs(area2) <= 1e-12
    area2_safe = np.where(degenerate, 1.0, area2)

    def d_dx(f0, f1, f2):
        return (f0 * (y1 - y2) + f1 * (y2 - y0) + f2 * (y0 - y1)) / area2_safe

    def d_dy(f0, f1, f2):
        return (f0 * (x2 - x1) + f1 * (x0 - x2) + f2 * (x1 - x0)) / area2_safe

    vx, vy = vel[:, 0].astype(np.float64), vel[:, 1].astype(np.float64)
    dvx_dy = d_dy(vx[i0], vx[i1], vx[i2])
    dvy_dx = d_dx(vy[i0], vy[i1], vy[i2])
    curl_cell = np.where(degenerate, 0.0, dvy_dx - dvx_dy)

    areas = np.abs(area2) / 2.0
    areas = np.where(degenerate, 0.0, areas)
    flat_idx = cells.ravel()
    flat_w = np.repeat(areas, 3)
    num = np.zeros(mesh_pos.shape[0], dtype=np.float64)
    den = np.zeros(mesh_pos.shape[0], dtype=np.float64)
    np.add.at(num, flat_idx, flat_w * np.repeat(curl_cell, 3))
    np.add.at(den, flat_idx, flat_w)
    omega = num / np.maximum(den, 1e-12)
    return np.abs(omega).astype(np.float32)


# ---------------------------------------------------------------------------
# Example loading and PCA baseline helper
# ---------------------------------------------------------------------------


def load_examples_by_index(
    data_dir: Path,
    split: str,
    wanted: Sequence[int],
) -> dict[int, dict[str, np.ndarray]]:
    """Stream a split's TFRecord and return only the requested example indices."""
    wanted_sorted = sorted(set(int(i) for i in wanted))
    if not wanted_sorted:
        return {}
    wanted_set = set(wanted_sorted)
    found: dict[int, dict[str, np.ndarray]] = {}
    last_idx = wanted_sorted[-1]
    for idx, ex in enumerate(split_reader(data_dir, split)):
        if idx in wanted_set:
            found[idx] = ex
        if idx >= last_idx:
            break
    missing = [i for i in wanted_sorted if i not in found]
    if missing:
        raise IndexError(f"Split '{split}' has no examples at index {missing}")
    return found


def fit_pca_basis(
    paths: Sequence[Path],
    n_components: int,
    max_files: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA on a deterministic sample of embedding files.

    Returns ``(mean [d_in], basis [d_in, m])`` where ``basis`` columns are the
    top-``m`` principal directions (raw embeddings, centered by the sample
    mean).  Fitting uses an eigendecomposition of the ``d_in x d_in``
    covariance matrix, which is cheap for ``d_in=128``.
    """
    if not paths:
        raise ValueError("No embedding files for PCA")
    n_pick = min(max(int(max_files), 1), len(paths))
    idxs = (
        np.linspace(0, len(paths) - 1, n_pick).astype(int)
        if n_pick > 1
        else np.array([0])
    )
    idxs = np.unique(idxs)
    sample_arrays = [np.load(paths[int(i)]).astype(np.float64) for i in idxs]
    sample = np.concatenate(sample_arrays, axis=0)
    del sample_arrays
    n_rows, dim = sample.shape
    if n_rows < 2:
        raise ValueError("Need at least two rows to fit PCA")
    mean = sample.mean(axis=0)
    centered = sample - mean[None, :]
    cov = (centered.T @ centered) / float(n_rows - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    m = max(1, min(int(n_components), dim, n_rows - 1))
    basis = eigvecs[:, order[:m]]
    return mean.astype(np.float32), basis.astype(np.float32)
