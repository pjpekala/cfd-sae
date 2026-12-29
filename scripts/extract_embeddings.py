#!/usr/bin/env python3
"""Phase-3 embedding extraction entrypoint.

Loads a trained MGN (best.pt), runs inference over a split, and writes the
pre-decoder node embeddings h_i (paper's frozen embedding for the SAE) as
chunked .npy files under embeddings/<run>/<split>/.

Per the paper (arXiv:2507.16069 §3.2) the SAE trains on TEST-split embeddings,
so default split is "test".

Run:
    uv run python scripts/extract_embeddings.py --hardware macbook \
        --run-name train-mgn --split test --max-batches 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.cli import add_common_args
from src.config import (
    load_hardware_config,
    read_stage_config,
    write_resolved_config,
    write_run_metadata,
)
from src.env import get_env
from src.models.mgn import MeshGraphNet, MGNConfig
from src.utils.checkpoint import load_checkpoint_file, load_latest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract MGN node embeddings.")
    add_common_args(parser, include_resume=False)
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "valid", "test"],
        help="Split to extract (paper uses test).",
    )
    parser.add_argument(
        "--max-examples", type=int, default=None, help="Cap number of examples (smoke)."
    )
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name that produced the MGN checkpoint (default: this run-name).",
    )
    parser.add_argument(
        "--checkpoint",
        choices=["best", "latest"],
        default="best",
        help="Which MGN checkpoint to extract from (best validation; falls back to latest).",
    )
    parser.add_argument(
        "--no-normalize", action="store_true", help="Disable feature normalization."
    )
    return parser.parse_args()


def to_tensors(sample, device: str):
    import numpy as np

    def t(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=device)

    return (
        t(sample.node_features),
        t(sample.edge_index).to(torch.long),
        t(sample.edge_attr),
    )


def main() -> None:
    args = parse_args()
    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="extract",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    config = load_hardware_config(env.root, env.hardware)
    config_path = write_resolved_config(env, config, stage="extract")
    _ = write_run_metadata(env, vars(args), config, stage="extract")

    # Load the MGN checkpoint from the training run.
    mgn_run_name = args.mgn_run or env.run_name
    mgn_ckpt_dir = env.ckpt_root / mgn_run_name
    mgn_run_dir = env.run_dir if mgn_run_name == env.run_name else env.run_dir.parent / mgn_run_name
    ckpt = None
    ckpt_path = None
    if args.checkpoint == "best":
        best_path = mgn_ckpt_dir / "best.pt"
        if best_path.exists():
            ckpt = load_checkpoint_file(best_path)
            ckpt_path = best_path
    if ckpt is None:
        ckpt = load_latest(mgn_ckpt_dir)
        if ckpt is not None:
            ckpt_path = sorted(mgn_ckpt_dir.glob("epoch_*.pt"))[-1]
    if ckpt is None:
        raise FileNotFoundError(
            f"No MGN checkpoint in {mgn_ckpt_dir}. Train MGN with --run-name {mgn_run_name} first."
        )
    print(f"[extract] checkpoint={ckpt_path}")

    # Build the model from the architecture recorded in the checkpoint so
    # extraction always uses the same depth/history/dims the weights were
    # trained with (never the current hardware preset).
    model_cfg_dict = ckpt.get("model_config")
    if model_cfg_dict is None:
        snapshot = read_stage_config(mgn_run_dir, "mgn")
        if snapshot is None:
            raise ValueError(
                "MGN checkpoint has no model_config and no mgn config snapshot exists; "
                "retrain with the current train_mgn.py."
            )
        m = snapshot.get("mgn", {})
        from src.data.cylinder_flow import node_feature_dim

        history_frames = int(m.get("history_frames", 6))
        model_cfg_dict = {
            "hidden_dim": int(m.get("hidden_dim", 128)),
            "edge_dim": 3,
            "node_in_dim": node_feature_dim(history_frames),
            "message_passing_steps": int(m.get("message_passing_steps", 9)),
            "mlp_hidden": int(m.get("mlp_hidden", 128)),
            "mlp_layers": int(m.get("mlp_layers", 3)),
            "encoder_layers": int(m.get("encoder_layers", 1)),
            "decoder_layers": int(m.get("decoder_layers", 1)),
        }
    cfg = MGNConfig(**model_cfg_dict)
    hist_width = cfg.node_in_dim - 4 - 2
    if hist_width <= 0 or hist_width % 2 != 0:
        raise ValueError(
            f"Invalid node_in_dim={cfg.node_in_dim}: expected 6 + 2*history_frames."
        )
    history_frames = hist_width // 2
    print(f"[extract] MGN cfg: {model_cfg_dict} (history_frames={history_frames})")
    model = MeshGraphNet(cfg).to(env.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    from src.data.cylinder_flow import build_sample, normalize_graph_sample, split_reader

    stats = None
    if not args.no_normalize:
        from src.data.cylinder_flow import compute_stats, load_stats, save_stats, stats_path

        sp = stats_path(env.data_dir)
        if sp.exists():
            stats = load_stats(env.data_dir)
            print(f"[normalize] loaded stats from {sp}")
        else:
            print("[normalize] computing stats over train split...")
            stats = compute_stats(env.data_dir, "train")
            save_stats(stats, env.data_dir)
            print(f"[normalize] saved stats to {sp}")

    out_dir = env.embed_root / mgn_run_name / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    total_vectors = 0
    with torch.no_grad():
        for ex_i, example in enumerate(split_reader(env.data_dir, args.split)):
            if args.max_examples is not None and ex_i >= args.max_examples:
                break
            n_frames = example["velocity"].shape[0]
            for fr in range(n_frames - 1):
                sample = build_sample(example, frame=fr, history_frames=history_frames)
                if stats is not None:
                    sample = normalize_graph_sample(sample, stats)
                nf, ei, ea = to_tensors(sample, env.device)
                h = model.node_embeddings(nf, ei, ea)  # [N, hidden]
                # Save [N, hidden] float32, one file per (example, frame).
                out_path = out_dir / f"ex{ex_i:05d}_fr{fr:04d}.npy"
                arr = h.detach().cpu().numpy().astype("float32")
                # Chunked write: numpy save is already chunk-friendly per file.
                import numpy as np

                np.save(out_path, arr)
                written += 1
                total_vectors += arr.shape[0]

    print(f"[extract] split={args.split} files={written} node_vectors={total_vectors}")
    print(f"  out_dir={out_dir}")
    print(f"  config={config_path}")


if __name__ == "__main__":
    main()
