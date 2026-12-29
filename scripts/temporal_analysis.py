#!/usr/bin/env python3
"""Global vs time-local Top-K saliency and Jaccard similarity (paper §4.4, §5.1).

For one selected test case, computes:
  - global Top-K salient dimensions K^G from ``analysis.json`` (or streaming
    over the split when absent/short);
  - per-snapshot Top-K dimensions K_t^T from scores ``s_d(t) = g({z_{i,t}^{(d)}}_i)``
    for Variance, MeanAbs, and Entropy (Table 1);
  - Jaccard similarity ``J(t) = |K^G ∩ K_t^T| / |K^G ∪ K_t^T|`` (Eq. 8).

Outputs:
  - runs/<run>/temporal_analysis.json (global Top-K, per-frame J(t), means)
  - runs/<run>/temporal_scores_exNNNNN.npz (per-snapshot scores ``[T, hidden]``)
  - runs/<run>/figures/fig1_jaccard_k<K>_ex<example>.png (paper Fig. 1)

Run:
    uv run python scripts/temporal_analysis.py --hardware colab \
        --run-name myrun --split test --example 0 --top-k 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    DEFAULT_ENTROPY_BINS,
    METRICS,
    compute_snapshot_scores,
    encode_arrays,
    file_index_map,
    jaccard_index,
    load_or_compute_global_top_k,
    top_dims,
)
from src.cli import add_common_args
from src.config import load_hardware_config, write_resolved_config, write_run_metadata
from src.env import get_env
from src.models.sae import load_trained_sae
from src.utils.io import write_json
from src.visualize import jaccard_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Global vs time-local Top-K saliency + Jaccard J(t)."
    )
    add_common_args(parser, include_resume=False)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name whose embeddings to use (default: this run-name).",
    )
    parser.add_argument("--example", type=int, default=0, help="Test-case index to evaluate.")
    parser.add_argument("--top-k", type=int, default=50, help="K salient latent dims.")
    parser.add_argument(
        "--metrics",
        default=",".join(METRICS),
        help="Comma-separated metrics (default: variance,mean_abs,entropy).",
    )
    parser.add_argument("--entropy-bins", type=int, default=DEFAULT_ENTROPY_BINS)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Cap evaluated snapshots (default: all available frames of the example).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Embedding files per streaming group when recomputing global scores.",
    )
    parser.add_argument(
        "--score-max-files",
        type=int,
        default=None,
        help="Cap files used when recomputing global scores (smoke/debug).",
    )
    parser.add_argument(
        "--no-save-scores",
        action="store_true",
        help="Do not write per-snapshot score arrays (.npz).",
    )
    return parser.parse_args()


def parse_metrics(raw: str) -> list[str]:
    metrics = [m.strip() for m in raw.split(",") if m.strip()]
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise ValueError(f"Unknown metrics {bad}; choose from {list(METRICS)}")
    if not metrics:
        raise ValueError("At least one metric is required.")
    return metrics


def main() -> None:
    args = parse_args()
    metrics = parse_metrics(args.metrics)
    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1")

    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="temporal_analysis",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    config = load_hardware_config(env.root, env.hardware)
    if args.batch_size is None:
        args.batch_size = int(config.get("analysis_batch_size", 100))
    write_resolved_config(env, config, stage="temporal_analysis")
    _ = write_run_metadata(env, vars(args), config, stage="temporal_analysis")

    embed_dir = env.embed_root / (args.mgn_run or env.run_name)
    sae, _ = load_trained_sae(env.sae_ckpt_dir)
    entries = file_index_map(embed_dir, args.split)
    if not entries:
        raise FileNotFoundError(f"No embeddings at {embed_dir / args.split}.")
    paths = [e[0] for e in entries]
    first = np.load(paths[0], mmap_mode="r")
    input_dim = int(first.shape[1])
    if input_dim != sae.cfg.input_dim:
        raise ValueError(
            f"Embedding dim {input_dim} != SAE input_dim {sae.cfg.input_dim} "
            f"for {embed_dir / args.split}"
        )

    global_dims = load_or_compute_global_top_k(
        paths,
        sae,
        metrics,
        args.top_k,
        analysis_path=env.run_dir / "analysis.json",
        split=args.split,
        entropy_bins=args.entropy_bins,
        group_files=args.batch_size,
        max_files=args.score_max_files,
        progress_every=max(1, len(paths) // 20) if len(paths) >= 20 else None,
    )
    global_sets = {m: set(int(i) for i in global_dims[m]) for m in metrics}

    example_entries = sorted(
        (e for e in entries if e[1] == args.example),
        key=lambda e: e[2],
    )
    if not example_entries:
        raise FileNotFoundError(
            f"No embeddings for example {args.example} in {embed_dir / args.split}."
        )
    if args.max_frames is not None:
        example_entries = example_entries[: max(int(args.max_frames), 0)]
    frames = [int(e[2]) for e in example_entries]
    n_frames = len(example_entries)
    print(
        f"[temporal] embeddings={embed_dir} split={args.split} example={args.example} "
        f"frames={n_frames} top_k={args.top_k} metrics={metrics}"
    )

    jaccard: dict[str, list[float]] = {m: [] for m in metrics}
    snapshot_scores: dict[str, list[np.ndarray]] = {m: [] for m in metrics}
    n_latents: int | None = None
    for idx, (path, _ex, fr) in enumerate(example_entries):
        arr = np.load(path).astype("float32", copy=False)
        z = encode_arrays(sae, arr)
        if n_latents is None:
            n_latents = int(z.shape[1])
        scores_t = compute_snapshot_scores(z, entropy_bins=args.entropy_bins)
        local_top = top_dims(scores_t, args.top_k)
        for m in metrics:
            snapshot_scores[m].append(scores_t[m].astype(np.float32))
            j_val = jaccard_index(global_sets[m], local_top[m])
            jaccard[m].append(float(j_val))
        if idx == 0 or (idx + 1) % 50 == 0 or idx + 1 == n_frames:
            print(f"  [temporal] frame {idx + 1}/{n_frames} (t={fr})")

    summary: dict[str, float] = {
        m: float(np.mean(vals)) if vals else float("nan") for m, vals in jaccard.items()
    }
    std: dict[str, float] = {
        m: float(np.std(vals)) if vals else float("nan") for m, vals in jaccard.items()
    }

    fig_dir = env.run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"fig1_jaccard_k{args.top_k}_ex{args.example}.png"
    fig = jaccard_plot(
        jaccard,
        frames=frames,
        title=(
            f"Global vs time-local Top-{args.top_k} Jaccard "
            f"(example {args.example})"
        ),
    )
    fig.savefig(fig_path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)

    scores_path: Path | None = None
    if not args.no_save_scores:
        scores_path = env.run_dir / f"temporal_scores_ex{args.example:05d}.npz"
        payload = {
            "frames": np.asarray(frames, dtype=np.int64),
            "global_top_k": np.asarray(
                [global_dims[m] for m in metrics], dtype=np.int64
            ),
            "metrics": np.asarray(metrics),
        }
        for m in metrics:
            payload[f"scores_{m}"] = (
                np.stack(snapshot_scores[m], axis=0)
                if snapshot_scores[m]
                else np.empty((0, n_latents or 0), dtype=np.float32)
            )
        np.savez_compressed(scores_path, **payload)

    results = {
        "split": args.split,
        "mgn_run": args.mgn_run or env.run_name,
        "example": int(args.example),
        "n_frames": int(n_frames),
        "n_latents": int(n_latents or 0),
        "frames": frames,
        "top_k": int(args.top_k),
        "metrics": metrics,
        "entropy_bins": int(args.entropy_bins),
        "global_top_k": {m: [int(i) for i in global_dims[m]] for m in metrics},
        "jaccard": {m: jaccard[m] for m in metrics},
        "mean_jaccard": summary,
        "std_jaccard": std,
        "figure": str(fig_path.relative_to(env.run_dir)),
        "temporal_scores": (
            str(scores_path.relative_to(env.run_dir)) if scores_path is not None else None
        ),
    }
    out_path = env.run_dir / "temporal_analysis.json"
    write_json(out_path, results)

    print(f"[temporal] example={args.example} frames={n_frames}")
    for m in metrics:
        print(
            f"  {m:<10} mean J={summary[m]:.3f} +/- {std[m]:.3f} "
            f"(global top-{args.top_k}: {[int(i) for i in global_dims[m][:8]]}...)"
        )
    print(f"  figure={fig_path}")
    if scores_path is not None:
        print(f"  scores={scores_path}")
    print(f"  results={out_path}")


if __name__ == "__main__":
    main()
