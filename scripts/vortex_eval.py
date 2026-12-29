#!/usr/bin/env python3
"""Quantitative vortex-alignment evaluation (arXiv:2507.16069 §5.4, Table 2).

Protocol: at each snapshot, take the top-10 % nodes by |vorticity| (mesh
linear-triangle curl, Holmen et al. 2012) as ground truth; score how well each
method's top-eta node selection overlaps that mask; average precision /
recall / F1 / Jaccard over time.  By default eta = round(0.10 * N), matching
the paper's random-baseline precision of ~0.10.

Methods:
  - SAE (variance / mean_abs / entropy): ranked by aggregated activation
    a_{i,t} = sum_{d in K^G} z_{i,t}^{(d)} using each metric's global Top-K
    salient dims.
  - Embedding-norm: ranked by ||h_{i,t}||_2.
  - PCA: raw embeddings projected onto the first m = floor(K / kappa)
    principal components (kappa = SAE expansion factor), ranked by projection
    norm.
  - Random: uniform random node ranking (seeded).

Run:
    uv run python scripts/vortex_eval.py --hardware colab --run-name myrun \
        --split test --example 0 --top-k 50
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
    encode_arrays,
    fit_pca_basis,
    load_examples_by_index,
    load_or_compute_global_top_k,
    node_vorticity,
    overlap_metrics,
    select_top_eta,
)
from src.cli import add_common_args
from src.config import load_hardware_config, write_resolved_config, write_run_metadata
from src.env import get_env
from src.models.sae import load_trained_sae
from src.utils.io import write_json

GT_FRACTION = 0.10  # paper: top-10 % vorticity nodes are the ground truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Table-2 vortex-alignment evaluation.")
    add_common_args(parser, include_resume=False)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name whose embeddings to use (default: this run-name).",
    )
    parser.add_argument("--example", type=int, default=0)
    parser.add_argument(
        "--examples",
        default=None,
        help="Optional comma-separated example indices (overrides --example).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="K salient SAE dims per metric (paper Fig. 1 uses 50).",
    )
    parser.add_argument(
        "--eta",
        type=int,
        default=None,
        help="Node budget (absolute count). Default: round(GT_FRACTION * N).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Cap evaluated frames per example (default: all available frames).",
    )
    parser.add_argument(
        "--entropy-bins",
        type=int,
        default=DEFAULT_ENTROPY_BINS,
        help="Entropy bins if global scores must be recomputed.",
    )
    parser.add_argument(
        "--score-max-files",
        type=int,
        default=None,
        help="Cap files used to recompute global Top-K dims on the fly.",
    )
    parser.add_argument(
        "--pca-max-files",
        type=int,
        default=50,
        help="Embedding files used to fit the PCA baseline basis.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Embedding files per streaming group when recomputing global scores.",
    )
    return parser.parse_args()


def default_eta(n_nodes: int) -> int:
    return max(1, int(round(GT_FRACTION * n_nodes)))


def parse_examples(args: argparse.Namespace) -> list[int]:
    if args.examples is not None:
        try:
            examples = [int(v.strip()) for v in args.examples.split(",") if v.strip()]
        except ValueError as exc:
            raise ValueError(f"Invalid --examples: {args.examples!r}") from exc
        if not examples:
            raise ValueError("--examples cannot be empty")
    else:
        examples = [int(args.example)]
    if any(e < 0 for e in examples):
        raise ValueError("Example indices must be >= 0")
    return list(dict.fromkeys(examples))


def main() -> None:
    args = parse_args()
    examples = parse_examples(args)
    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1")

    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="vortex_eval",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    config = load_hardware_config(env.root, env.hardware)
    if args.batch_size is None:
        args.batch_size = int(config.get("analysis_batch_size", 100))
    write_resolved_config(env, config, stage="vortex_eval")
    _ = write_run_metadata(env, vars(args), config, stage="vortex_eval")

    embed_dir = env.embed_root / (args.mgn_run or env.run_name)
    split_dir = embed_dir / args.split
    paths = sorted(split_dir.glob("ex*_fr*.npy"))
    if not paths:
        raise FileNotFoundError(f"No embeddings at {split_dir}.")
    sae, _ = load_trained_sae(env.sae_ckpt_dir)
    first = np.load(paths[0], mmap_mode="r")
    if int(first.shape[1]) != sae.cfg.input_dim:
        raise ValueError(
            f"Embedding dim {first.shape[1]} != SAE input_dim {sae.cfg.input_dim}"
        )

    dims = load_or_compute_global_top_k(
        paths,
        sae,
        METRICS,
        args.top_k,
        analysis_path=env.run_dir / "analysis.json",
        split=args.split,
        entropy_bins=args.entropy_bins,
        group_files=args.batch_size,
        max_files=args.score_max_files,
        progress_every=max(1, len(paths) // 20) if len(paths) >= 20 else None,
    )

    k_pca = max(1, int(args.top_k // max(int(sae.cfg.expansion), 1)))
    pca_mean, pca_basis = fit_pca_basis(paths, k_pca, max_files=args.pca_max_files)
    print(
        f"[vortex_eval] embeddings={embed_dir} split={args.split} "
        f"K={args.top_k} kappa={sae.cfg.expansion} PCA-m={pca_basis.shape[1]}"
    )

    examples_data = load_examples_by_index(env.data_dir, args.split, examples)
    methods = [f"sae_{m}" for m in METRICS] + ["embedding_norm", "pca", "random"]
    per_method: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rng = np.random.default_rng(args.seed)
    example_details: list[dict[str, int]] = []

    for ex_idx in examples:
        example = examples_data[ex_idx]
        mesh_pos = example["mesh_pos"].astype(np.float32)
        cells = example["cells"].astype(np.int64)
        velocity = example["velocity"].astype(np.float32)
        n_nodes = int(mesh_pos.shape[0])
        n_available = int(velocity.shape[0]) - 1
        frame_limit = n_available if args.max_frames is None else min(args.max_frames, n_available)
        frame_limit = max(0, frame_limit)
        eta = int(args.eta) if args.eta is not None else default_eta(n_nodes)
        eta = max(1, min(eta, n_nodes))
        gt_count = max(1, int(round(GT_FRACTION * n_nodes)))
        example_details.append(
            {
                "example": int(ex_idx),
                "n_nodes": n_nodes,
                "n_frames": frame_limit,
                "eta": eta,
                "gt_count": gt_count,
            }
        )
        print(
            f"[vortex_eval] example={ex_idx} nodes={n_nodes} frames={frame_limit} "
            f"eta={eta} (GT top-{gt_count})"
        )

        for fr in range(frame_limit):
            p = split_dir / f"ex{ex_idx:05d}_fr{fr:04d}.npy"
            if not p.exists():
                raise FileNotFoundError(f"Missing embedding file {p}")
            h = np.load(p).astype("float32", copy=False)
            if h.shape[0] != n_nodes:
                raise ValueError(
                    f"Embedding node count {h.shape[0]} != mesh nodes {n_nodes} at {p}"
                )
            z = encode_arrays(sae, h)
            omega = node_vorticity(mesh_pos, cells, velocity[fr])
            gt_idx = select_top_eta(omega, gt_count)

            def _eval(scores_vec: np.ndarray) -> dict[str, float]:
                sel = select_top_eta(scores_vec, eta)
                return overlap_metrics(sel, gt_idx)

            per_method["embedding_norm"].append(_eval(np.linalg.norm(h, axis=1)))
            centered = h - pca_mean[None, :]
            proj = centered @ pca_basis
            per_method["pca"].append(_eval(np.linalg.norm(proj, axis=1)))
            rand_scores = rng.permutation(n_nodes).astype(np.float64)
            per_method["random"].append(_eval(rand_scores))
            for m in METRICS:
                agg = z[:, dims[m]].sum(axis=1)  # a_{i,t}
                per_method[f"sae_{m}"].append(_eval(agg))
            if fr == 0 or (fr + 1) % 50 == 0 or fr + 1 == frame_limit:
                print(f"  [vortex_eval] example {ex_idx}: frame {fr + 1}/{frame_limit}")

    metric_keys = ("precision", "recall", "f1", "jaccard")
    means: dict[str, dict[str, float]] = {}
    stds: dict[str, dict[str, float]] = {}
    n_total_frames = 0
    for name in methods:
        vals = per_method[name]
        n_total_frames = max(n_total_frames, len(vals))
        if not vals:
            continue
        means[name] = {
            k: float(np.mean([m[k] for m in vals])) for k in metric_keys
        }
        stds[name] = {
            k: float(np.std([m[k] for m in vals])) for k in metric_keys
        }
    if n_total_frames == 0:
        raise RuntimeError("No frames were evaluated.")

    print(
        f"\n[vortex_eval] examples={examples} frames evaluated: {n_total_frames}, "
        f"K={args.top_k}, PCA-m={pca_basis.shape[1]}"
    )
    print(f"{'method':<18} {'prec':>6} {'rec':>6} {'F1':>6} {'Jacc':>6}")
    for name in methods:
        r = means.get(name)
        if r is None:
            continue
        print(
            f"{name:<18} {r['precision']:>6.3f} {r['recall']:>6.3f} "
            f"{r['f1']:>6.3f} {r['jaccard']:>6.3f}"
        )

    payload = {
        "split": args.split,
        "mgn_run": args.mgn_run or env.run_name,
        "examples": examples,
        "example_details": example_details,
        "n_frames": int(n_total_frames),
        "top_k": int(args.top_k),
        "entropy_bins": int(args.entropy_bins),
        "pca_m": int(pca_basis.shape[1]),
        "gt_fraction": GT_FRACTION,
        "global_top_k": {m: [int(i) for i in dims[m]] for m in METRICS},
        "methods": means,
        "methods_std": stds,
    }
    if len(examples) == 1:
        payload["example"] = int(examples[0])
        payload["eta"] = int(example_details[0]["eta"])
        payload["n_nodes"] = int(example_details[0]["n_nodes"])
    out_path = env.run_dir / "vortex_eval.json"
    write_json(out_path, payload)
    print(f"\n[vortex_eval] wrote {out_path}")


if __name__ == "__main__":
    main()
