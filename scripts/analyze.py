#!/usr/bin/env python3
"""Phase-3 SAE analysis entrypoint.

Loads a trained SAE + extracted embeddings and computes interpretability
diagnostics per arXiv:2507.16069:
  - reconstruction MSE, mean L1 of codes (sparsity proxy)
  - per-latent Top-K saliency using the three Table-1 scores:
      Variance   s_var(d) = var over samples of z_{i,d}
      MeanAbs    s_abs(d) = mean |z_{i,d}|
      Entropy    s_ent(d) = -sum_b p_{b,d} log p_{b,d} over B histogram bins
Results are written to runs/<run>/analysis.json.

Run:
    uv run python scripts/analyze.py --hardware macbook --run-name myrun \
        --split test --top-k 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.cli import add_common_args
from src.config import load_hardware_config, write_resolved_config, write_run_metadata
from src.env import get_env
from src.models.sae import load_trained_sae
from src.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze SAE outputs.")
    add_common_args(parser, include_resume=False)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--entropy-bins", type=int, default=50)
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name whose embeddings to use (default: this run-name).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of embedding files per batch (RAM control). Defaults to hardware "
        "config analysis_batch_size.",
    )
    return parser.parse_args()


def _embedding_paths(embed_dir: Path, split: str) -> list[Path]:
    d = embed_dir / split
    if not d.exists():
        raise FileNotFoundError(f"No embeddings at {d}.")
    paths = sorted(d.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy in {d}.")
    return paths


def load_normalizer(embed_dir: Path) -> None:
    """Compatibility shim for the analysis notebook.

    SAE training/analysis now operates on raw frozen embeddings (centering is
    handled by the model's ``b_dec``), so there is no external embedding
    normalizer to load.
    """
    return None


def normalize(arr: np.ndarray, stats: None) -> np.ndarray:
    """Compatibility shim: no-op when no normalizer exists."""
    return arr


def load_all_codes_batch(
    embed_dir: Path, split: str, sae_run_dir: Path, batch_size: int = 500
) -> tuple[list[np.ndarray], None]:
    """Encode embeddings into SAE codes in batches (used by the analysis notebook).

    Embeddings are fed raw to the SAE (no z-score normalization; the SAE's
    ``b_dec`` handles centering). Returns ``(code_batches, None)``.
    """
    paths = _embedding_paths(embed_dir, split)
    sae, _ = load_trained_sae(sae_run_dir)
    code_batches: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            arrs = [np.load(p).astype("float32") for p in paths[i : i + batch_size]]
            x = torch.as_tensor(np.concatenate(arrs, axis=0), dtype=torch.float32)
            z = sae.encode(x)
            code_batches.append(z.cpu().numpy())
    return code_batches, None


def compute_salient_scores_incremental(
    code_batches: list[np.ndarray],
    entropy_bins: int = 50,
    bins: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute the three Table-1 scores from code batches.

    Entropy uses per-latent global bin edges (min..max over all batches) so
    histograms are comparable across batches. ``bins`` is an alias for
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
        zb = np.asarray(z_batch, dtype=np.float64)
        for d in range(n_latents):
            lo, hi = float(z_min[d]), float(z_max[d])
            if hi <= lo:
                continue
            hist, _ = np.histogram(zb[:, d], bins=n_bins, range=(lo, hi))
            hist_accum[d] += hist

    ent = np.zeros(n_latents, dtype=np.float64)
    for d in range(n_latents):
        p = hist_accum[d].astype(np.float64) / n_samples
        p = p[p > 0]
        ent[d] = -(p * np.log(p)).sum()

    return {"variance": variance, "mean_abs": mean_abs, "entropy": ent}


def main() -> None:
    args = parse_args()
    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="analyze",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    config = load_hardware_config(env.root, env.hardware)
    if args.batch_size is None:
        args.batch_size = int(config.get("analysis_batch_size", 500))
    write_resolved_config(env, config, stage="analyze")
    _ = write_run_metadata(env, vars(args), config, stage="analyze")

    try:
        sae, _ = load_trained_sae(env.sae_ckpt_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"No SAE checkpoint in {env.sae_ckpt_dir}. Train SAE first."
        ) from exc

    embed_dir = env.embed_root / (args.mgn_run or env.run_name)
    all_paths = _embedding_paths(embed_dir, args.split)
    first = np.load(all_paths[0], mmap_mode="r")
    input_dim = int(first.shape[1])
    if input_dim != sae.cfg.input_dim:
        raise ValueError(
            f"Embedding dim {input_dim} != SAE input_dim {sae.cfg.input_dim} "
            f"for {embed_dir / args.split}"
        )
    n_latents = int(sae.cfg.input_dim * sae.cfg.expansion)
    print(
        f"[analyze] embeddings={embed_dir} split={args.split} files={len(all_paths)} "
        f"input_dim={input_dim} n_latents={n_latents} expansion={sae.cfg.expansion}"
    )

    # Pass 1: reconstruction metrics, variance/mean-abs accumulators, and
    # per-latent min/max for globally consistent entropy bin edges.
    n_samples = 0
    total_mse = 0.0
    total_l1 = 0.0
    total_inactive = 0.0
    sum_z = np.zeros(n_latents, dtype=np.float64)
    sum_z_sq = np.zeros(n_latents, dtype=np.float64)
    sum_abs = np.zeros(n_latents, dtype=np.float64)
    z_min = np.full(n_latents, np.inf, dtype=np.float64)
    z_max = np.full(n_latents, -np.inf, dtype=np.float64)

    with torch.no_grad():
        for i in range(0, len(all_paths), args.batch_size):
            arrs = [np.load(p).astype("float32") for p in all_paths[i : i + args.batch_size]]
            x = torch.as_tensor(np.concatenate(arrs, axis=0), dtype=torch.float32)
            recon, z = sae(x)
            z_np = z.cpu().numpy().astype(np.float64)
            m_b = x.shape[0]
            n_samples += m_b
            total_mse += float(((recon - x) ** 2).mean().item()) * m_b
            total_l1 += float(z.abs().mean().item()) * m_b
            total_inactive += float((z.abs() < 1e-3).float().mean().item()) * m_b
            sum_z += z_np.sum(axis=0)
            sum_z_sq += (z_np**2).sum(axis=0)
            sum_abs += np.abs(z_np).sum(axis=0)
            z_min = np.minimum(z_min, z_np.min(axis=0))
            z_max = np.maximum(z_max, z_np.max(axis=0))

    recon_mse = total_mse / n_samples
    l1_mean = total_l1 / n_samples
    frac_inactive = total_inactive / n_samples
    variance = sum_z_sq / n_samples - (sum_z / n_samples) ** 2
    mean_abs = sum_abs / n_samples

    # Pass 2: entropy with per-latent global edges (lo..hi across ALL samples).
    hist_accum = np.zeros((n_latents, args.entropy_bins), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, len(all_paths), args.batch_size):
            arrs = [np.load(p).astype("float32") for p in all_paths[i : i + args.batch_size]]
            x = torch.as_tensor(np.concatenate(arrs, axis=0), dtype=torch.float32)
            z_np = sae.encode(x).cpu().numpy().astype(np.float64)
            for d in range(n_latents):
                lo, hi = float(z_min[d]), float(z_max[d])
                if hi <= lo:
                    continue
                hist, _ = np.histogram(z_np[:, d], bins=args.entropy_bins, range=(lo, hi))
                hist_accum[d] += hist

    ent = np.zeros(n_latents, dtype=np.float64)
    for d in range(n_latents):
        p = hist_accum[d].astype(np.float64) / n_samples
        p = p[p > 0]
        ent[d] = -(p * np.log(p)).sum()

    scores = {"variance": variance, "mean_abs": mean_abs, "entropy": ent}
    top_k_idx: dict[str, list[int]] = {}
    for name, s in scores.items():
        order = np.argsort(-s)[: args.top_k]
        top_k_idx[name] = [int(i) for i in order]

    results = {
        "split": args.split,
        "n_samples": int(n_samples),
        "input_dim": int(input_dim),
        "hidden_dim": int(n_latents),
        "n_latents": int(n_latents),
        "expansion": int(sae.cfg.expansion),
        "recon_mse": recon_mse,
        "mean_l1_codes": l1_mean,
        "frac_inactive_codes": frac_inactive,
        "top_k": args.top_k,
        "entropy_bins": args.entropy_bins,
        "top_k_latents": top_k_idx,
        "score_variance_topk": {
            str(k): float(scores["variance"][k]) for k in top_k_idx["variance"]
        },
        "score_meanabs_topk": {str(k): float(scores["mean_abs"][k]) for k in top_k_idx["mean_abs"]},
        "score_entropy_topk": {str(k): float(scores["entropy"][k]) for k in top_k_idx["entropy"]},
    }
    out_path = env.run_dir / "analysis.json"
    write_json(out_path, results)

    print(f"[analyze] split={args.split} samples={n_samples} hidden={n_latents}")
    print(f"  recon_mse={recon_mse:.6f} mean_l1={l1_mean:.6f} frac_inactive={frac_inactive:.3f}")
    print(f"  Top-{args.top_k} by Variance: {top_k_idx['variance'][:10]} ...")
    print(f"  Top-{args.top_k} by MeanAbs:  {top_k_idx['mean_abs'][:10]} ...")
    print(f"  Top-{args.top_k} by Entropy:  {top_k_idx['entropy'][:10]} ...")
    print(f"  results={out_path}")


if __name__ == "__main__":
    main()
