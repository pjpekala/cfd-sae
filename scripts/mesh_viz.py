#!/usr/bin/env python3
"""Mesh-space visualization of SAE latent activity (arXiv:2507.16069 §5.2-5.3).

Figure 2 -- aggregated activity: for each snapshot and node budget eta, rank
nodes by the cumulative activation ``a_{i,t} = sum_{d in K^G} z_{i,t}^{(d)}``
over the globally selected Top-K salient dimensions (default: variance metric)
and highlight the top-eta nodes on the mesh.

Figure 3 -- individual activity: three representative dimensions from the
mean-absolute Top-10, each across four snapshots with its top-eta nodes
(paper eta = 100).

Memory-safe: only the requested frames' codes are held in memory (one frame
at a time); global Top-K dims come from ``runs/<run>/analysis.json`` when
available, otherwise they are computed streaming.

Run:
    uv run python scripts/mesh_viz.py --hardware colab --run-name myrun \
        --split test --metric variance --top-k 50 \
        --etas 20,85,300 --frames 50,149,299,449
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
    load_examples_by_index,
    load_or_compute_global_top_k,
)
from src.cli import add_common_args
from src.config import load_hardware_config, write_resolved_config, write_run_metadata
from src.env import get_env
from src.models.sae import load_trained_sae
from src.utils.io import write_json
from src.visualize import mesh_top_eta_panel

DEFAULT_FRAMES = (50, 149, 299, 449)  # spread across the rollout
DEFAULT_ETAS = "20,85,300"  # paper Fig. 2 budgets: cylinder -> boundaries -> wake
FIG3_ETA = 100  # paper Fig. 3
FIG3_N_DIMS = 3  # paper Fig. 3 shows three representative dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mesh-space SAE visualization (Figs 2 & 3).")
    add_common_args(parser, include_resume=False)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name whose embeddings to use (default: this run-name).",
    )
    parser.add_argument(
        "--metric",
        default="variance",
        choices=list(METRICS),
        help="Saliency metric whose global Top-K dims drive Figure 2.",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--etas",
        default=DEFAULT_ETAS,
        help="Comma-separated eta node budgets for Figure 2 (paper: 20,85,300).",
    )
    parser.add_argument(
        "--example", type=int, default=0, help="Example index whose mesh/frames are drawn."
    )
    parser.add_argument(
        "--frames",
        default=None,
        help="Comma-separated frame indices (default: 50,149,299,449 filtered to available).",
    )
    parser.add_argument(
        "--no-fig3",
        dest="fig3",
        action="store_false",
        help="Skip Figure 3 (individual dimension footprints).",
    )
    parser.add_argument("--fig3-eta", type=int, default=FIG3_ETA)
    parser.add_argument("--fig3-n-dims", type=int, default=FIG3_N_DIMS)
    parser.add_argument(
        "--fig3-dims",
        default=None,
        help="Explicit comma-separated latent indices for Figure 3 "
        "(default: first 3 mean-abs Top-10 dims).",
    )
    parser.add_argument(
        "--entropy-bins",
        type=int,
        default=DEFAULT_ENTROPY_BINS,
        help="Entropy bins if global scores must be recomputed.",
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
    return parser.parse_args()


def _frame_codes(sae, embed_path: Path) -> np.ndarray:
    arr = np.load(embed_path).astype("float32", copy=False)
    return encode_arrays(sae, arr)


def _parse_int_list(raw: str, name: str) -> list[int]:
    try:
        values = [int(v.strip()) for v in raw.split(",") if v.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid comma-separated integers for {name}: {raw!r}") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty")
    return values


def _close(fig) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


def main() -> None:
    args = parse_args()
    import matplotlib.pyplot as plt

    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="mesh_viz",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    config = load_hardware_config(env.root, env.hardware)
    if args.batch_size is None:
        args.batch_size = int(config.get("analysis_batch_size", 100))
    write_resolved_config(env, config, stage="mesh_viz")
    _ = write_run_metadata(env, vars(args), config, stage="mesh_viz")

    embed_dir = env.embed_root / (args.mgn_run or env.run_name)
    split_dir = embed_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"No embeddings at {split_dir}.")
    sae, _ = load_trained_sae(env.sae_ckpt_dir)
    paths = sorted(split_dir.glob("ex*_fr*.npy"))
    if not paths:
        raise FileNotFoundError(f"No embedding files in {split_dir}.")

    metrics_needed = [args.metric]
    if args.fig3:
        metrics_needed.append("mean_abs")
    metrics_needed = list(dict.fromkeys(metrics_needed))
    dims = load_or_compute_global_top_k(
        paths,
        sae,
        metrics_needed,
        args.top_k,
        analysis_path=env.run_dir / "analysis.json",
        split=args.split,
        entropy_bins=args.entropy_bins,
        group_files=args.batch_size,
        max_files=args.score_max_files,
        progress_every=max(1, len(paths) // 20) if len(paths) >= 20 else None,
    )
    sel_dims = np.asarray(dims[args.metric], dtype=np.int64)
    print(f"[mesh_viz] Top-{args.top_k} {args.metric} dims: {sel_dims[:8].tolist()} ...")

    examples = load_examples_by_index(env.data_dir, args.split, [args.example])
    example = examples[args.example]
    mesh_pos = example["mesh_pos"].astype(np.float32)
    cells = example["cells"].astype(np.int64)
    n_nodes = int(mesh_pos.shape[0])
    n_available = int(example["velocity"].shape[0]) - 1
    if n_available < 1:
        raise ValueError(f"Example {args.example} has no frames with embeddings.")

    if args.frames is not None:
        frames = _parse_int_list(args.frames, "--frames")
        frames = [f for f in frames if 0 <= f < n_available]
    else:
        frames = [f for f in DEFAULT_FRAMES if 0 <= f < n_available]
        if not frames:
            n_pick = min(4, n_available)
            frames = [int(round(x)) for x in np.linspace(0, n_available - 1, n_pick)]
            frames = list(dict.fromkeys(frames))
    if not frames:
        raise ValueError(f"No usable frames in [0, {n_available - 1}] for example {args.example}.")

    z_frames: dict[int, np.ndarray] = {}
    for fr in frames:
        p = split_dir / f"ex{args.example:05d}_fr{fr:04d}.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing embedding file {p}")
        z_frames[fr] = _frame_codes(sae, p)

    etas = _parse_int_list(str(args.etas), "--etas") if args.etas else []
    fig_dir = env.run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # ---------- Figure 2: rows = eta budgets, columns = snapshots ----------
    if etas:
        n_cols = len(frames)
        n_rows = len(etas)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(3.2 * n_cols, 2.8 * n_rows),
            squeeze=False,
        )
        for r, eta in enumerate(etas):
            for c, fr in enumerate(frames):
                agg = z_frames[fr][:, sel_dims].sum(axis=1)  # a_{i,t}
                mesh_top_eta_panel(
                    axes[r, c],
                    mesh_pos,
                    cells,
                    agg,
                    eta,
                    title=f"t={fr}, eta={eta}",
                )
        fig.suptitle(
            f"Fig. 2 -- aggregated {args.metric} Top-{args.top_k} activity "
            f"(example {args.example})"
        )
        fig.tight_layout()
        out = fig_dir / f"fig2_{args.metric}_topK{args.top_k}_ex{args.example}.png"
        fig.savefig(out, dpi=150)
        _close(fig)
        saved.append(out)

    # ---------- Figure 3: rows = selected latent dims, columns = snapshots ----------
    fig3_dims: list[int] = []
    if args.fig3:
        if args.fig3_dims:
            fig3_dims = _parse_int_list(args.fig3_dims, "--fig3-dims")
        else:
            fig3_dims = [int(d) for d in np.asarray(dims["mean_abs"])[: args.fig3_n_dims]]
        n_latents = int(z_frames[frames[0]].shape[1])
        bad = [d for d in fig3_dims if d < 0 or d >= n_latents]
        if bad:
            raise ValueError(f"Figure-3 dims {bad} out of range [0, {n_latents - 1}]")
        if fig3_dims:
            n_cols = len(frames)
            n_rows = len(fig3_dims)
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(3.2 * n_cols, 2.8 * n_rows),
                squeeze=False,
            )
            for r, d in enumerate(fig3_dims):
                for c, fr in enumerate(frames):
                    mesh_top_eta_panel(
                        axes[r, c],
                        mesh_pos,
                        cells,
                        z_frames[fr][:, d],
                        args.fig3_eta,
                        title=f"latent {d}, t={fr}, eta={args.fig3_eta}",
                    )
            fig.suptitle(
                f"Fig. 3 -- individual latent footprints ({args.fig3_eta} top nodes, "
                f"mean-abs Top-10; example {args.example})"
            )
            fig.tight_layout()
            out = fig_dir / f"fig3_meanabs_eta{args.fig3_eta}_ex{args.example}.png"
            fig.savefig(out, dpi=150)
            _close(fig)
            saved.append(out)

    summary = {
        "split": args.split,
        "example": int(args.example),
        "n_nodes": n_nodes,
        "metric": args.metric,
        "top_k": int(args.top_k),
        "selected_dims": [int(d) for d in sel_dims],
        "global_top_k": {
            m: [int(i) for i in np.asarray(dims[m])] for m in metrics_needed
        },
        "frames": [int(f) for f in frames],
        "etas": [int(e) for e in etas],
        "fig3_dims": [int(d) for d in fig3_dims],
        "fig3_eta": int(args.fig3_eta),
        "figures": [p.name for p in saved],
    }
    write_json(env.run_dir / "mesh_viz_summary.json", summary)
    print(f"[mesh_viz] wrote {len(saved)} figures -> {fig_dir}")
    for p in saved:
        print(f"  {p.name}")
    print(f"  summary={env.run_dir / 'mesh_viz_summary.json'}")


if __name__ == "__main__":
    main()
