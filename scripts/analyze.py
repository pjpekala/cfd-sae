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

from src.analysis import (
    compute_salient_scores_incremental as _compute_scores_incremental,
)
from src.analysis import (
    embedding_paths,
    encode_arrays,
    streaming_salient_scores,
    top_dims,
)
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
    parser.add_argument(
        "--score-max-files",
        type=int,
        default=None,
        help="Cap embedding files scored (smoke/debug); default: all files.",
    )
    return parser.parse_args()


def load_normalizer(embed_dir: Path) -> None:
    """Compatibility shim for the analysis notebook.

    SAE training/analysis operates on raw frozen embeddings (centering is
    handled by the model's ``b_dec``), so there is no external normalizer.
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
    paths = embedding_paths(embed_dir, split)
    sae, _ = load_trained_sae(sae_run_dir)
    code_batches: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            arrs = [np.load(p).astype("float32") for p in paths[i : i + batch_size]]
            z = encode_arrays(sae, np.concatenate(arrs, axis=0))
            code_batches.append(z)
    return code_batches, None


def compute_salient_scores_incremental(
    code_batches: list[np.ndarray],
    entropy_bins: int = 50,
    bins: int | None = None,
) -> dict[str, np.ndarray]:
    """Notebook-compatible wrapper around ``src.analysis`` Table-1 scores."""
    return _compute_scores_incremental(code_batches, entropy_bins=entropy_bins, bins=bins)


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
    all_paths = embedding_paths(embed_dir, args.split)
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

    n_files = len(all_paths)
    progress_every = max(1, n_files // 20) if n_files >= 20 else None
    score_info = streaming_salient_scores(
        all_paths,
        sae,
        entropy_bins=args.entropy_bins,
        group_files=args.batch_size,
        max_files=args.score_max_files,
        progress_every=progress_every,
    )
    n_samples = int(score_info["n_rows"])
    recon_mse = float(score_info.get("recon_mse", 0.0))
    l1_mean = float(score_info["mean_l1"])
    frac_inactive = float(score_info["frac_inactive"])
    scores = {
        "variance": np.asarray(score_info["variance"], dtype=np.float64),
        "mean_abs": np.asarray(score_info["mean_abs"], dtype=np.float64),
        "entropy": np.asarray(score_info["entropy"], dtype=np.float64),
    }
    ranked = top_dims(scores, args.top_k)
    top_k_idx: dict[str, list[int]] = {
        name: [int(i) for i in ranked[name]] for name in ("variance", "mean_abs", "entropy")
    }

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
