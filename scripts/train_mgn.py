#!/usr/bin/env python3
"""Phase-3 MGN training entrypoint (resumable, paper-faithful)."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.cli import add_common_args
from src.config import (
    assert_resume_config_compatible,
    load_hardware_config,
    write_resolved_config,
    write_run_metadata,
)
from src.env import get_env
from src.models.mgn import MeshGraphNet, MGNConfig
from src.utils.checkpoint import load_latest, save_checkpoint
from src.utils.seed import set_seed

CRITICAL_MGN_KEYS: tuple[str, ...] = (
    "mgn.hidden_dim",
    "mgn.message_passing_steps",
    "mgn.mlp_hidden",
    "mgn.mlp_layers",
    "mgn.encoder_layers",
    "mgn.decoder_layers",
    "mgn.history_frames",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MGN (phase-3).")
    add_common_args(parser, include_resume=True)
    parser.add_argument("--epochs", type=int, default=None, help="Epoch override.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum TOTAL global optimizer steps. Training stops when global_step "
        "reaches this value (resume-safe; raise it to continue training).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Only 1 is supported: each step trains on one graph sample (paper/original MGN).",
    )
    parser.add_argument(
        "--save-every", type=int, default=200, help="Checkpoint every N global steps."
    )
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging.")
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.02,
        help="Gaussian noise std on input velocity history (normalized space). 0 to disable.",
    )
    parser.add_argument(
        "--no-normalize", action="store_true", help="Disable feature normalization."
    )
    parser.add_argument("--no-shuffle", action="store_true", help="Disable per-epoch shuffling.")
    return parser.parse_args()


def _tb_writer(tb_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return None
    try:
        return SummaryWriter(str(tb_dir))
    except Exception:
        return None


def to_tensors(sample, device: str):
    def t(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=device)

    return (
        t(sample.node_features),
        t(sample.edge_index).to(torch.long),
        t(sample.edge_attr),
        t(sample.target_velocity),
        t(sample.target_pressure),
    )


def lr_for_step(
    step: int, total_steps: int, lr_init: float = 1e-3, lr_final: float = 1e-7
) -> float:
    """Exponential LR schedule as a pure function of absolute step (resume-safe)."""
    if total_steps <= 0:
        return lr_init
    frac = min(max(step, 0) / total_steps, 1.0)
    return lr_init * (lr_final / lr_init) ** frac


def _epoch_samples(
    perm: np.ndarray, frame_counts: np.ndarray
) -> Iterator[tuple[int, int]]:
    """Yield ``(example_index, frame)`` in this epoch's training order."""
    for ei in perm:
        n = int(frame_counts[int(ei)])
        for fr in range(n):
            yield int(ei), fr


def _next_position(epoch: int, consumed: int, n_samples: int) -> tuple[int, int]:
    """Convert (epoch, consumed-in-epoch) to next (epoch, sample_idx)."""
    if consumed >= n_samples:
        return epoch + 1, 0
    return epoch, consumed


def _capture_rng_state() -> dict:
    state: dict = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        state["mps"] = torch.mps.get_rng_state().cpu()
    return state


def _restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    try:
        if state.get("torch") is not None:
            torch.set_rng_state(state["torch"].cpu())
        if state.get("numpy") is not None:
            np.random.set_state(state["numpy"])
        if state.get("python") is not None:
            random.setstate(state["python"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        mps_backend = getattr(torch.backends, "mps", None)
        if (
            state.get("mps") is not None
            and mps_backend is not None
            and mps_backend.is_available()
        ):
            torch.mps.set_rng_state(state["mps"])
    except Exception as exc:  # pragma: no cover - best effort cross-version resume
        print(f"[resume] WARNING: could not restore RNG state: {exc}")


@torch.no_grad()
def evaluate_valid_loss(
    model: MeshGraphNet,
    data_dir: Path,
    valid_locs,
    history_frames: int,
    stats,
    device: str,
    max_examples: int = 16,
) -> float | None:
    """Mean MGN loss on a fixed, evenly spaced sample of validation examples."""
    from src.data.cylinder_flow import (
        build_sample,
        normalize_graph_sample,
        read_example_at,
    )

    usable = [loc for loc in valid_locs if loc.n_frames >= 2]
    if not usable:
        return None
    n = min(max_examples, len(usable))
    idxs = np.linspace(0, len(usable) - 1, n).astype(int)
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for idx in idxs:
        ex = read_example_at(data_dir, "valid", usable[int(idx)])
        n_frames = int(ex["velocity"].shape[0])
        frame = min(max(n_frames // 2, 0), n_frames - 2)
        sample = build_sample(ex, frame=frame, history_frames=history_frames)
        if stats is not None:
            sample = normalize_graph_sample(sample, stats)
        nf, ei, ea, tv, tp = to_tensors(sample, device)
        pred_vel, pred_pres = model(nf, ei, ea)
        loss = model.loss(pred_vel, pred_pres, tv, tp)
        total += float(loss.item())
        count += 1
    if was_training:
        model.train()
    return total / max(count, 1)


def main() -> None:
    args = parse_args()
    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="mgn",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    if args.resume and env.run_name_generated:
        raise ValueError("--resume requires an explicit --run-name.")
    if args.batch_size is not None and args.batch_size != 1:
        raise ValueError(
            "train_mgn trains one graph per step; only --batch-size 1 is supported."
        )

    config = load_hardware_config(env.root, env.hardware)
    mgn_cfg = config.setdefault("mgn", {})
    mgn_cfg.setdefault("hidden_dim", 128)
    mgn_cfg.setdefault("message_passing_steps", 9)
    mgn_cfg.setdefault("mlp_hidden", 128)
    mgn_cfg.setdefault("mlp_layers", 3)
    mgn_cfg.setdefault("encoder_layers", 1)
    mgn_cfg.setdefault("decoder_layers", 1)
    mgn_cfg.setdefault("history_frames", 6)
    mgn_cfg.setdefault("epochs", 1)
    mgn_cfg.setdefault("val_max_samples", 16)
    if args.epochs is not None:
        mgn_cfg["epochs"] = args.epochs

    if args.resume:
        assert_resume_config_compatible(env.run_dir, config, "mgn", CRITICAL_MGN_KEYS)

    set_seed(args.seed)

    write_resolved_config(env, config, stage="mgn")
    _ = write_run_metadata(env, vars(args), config, stage="mgn")

    from src.data.cylinder_flow import (
        build_sample,
        build_split_index,
        compute_stats,
        load_stats,
        node_feature_dim,
        normalize_graph_sample,
        read_example_at,
        save_stats,
        stats_path,
    )

    history_frames = int(mgn_cfg["history_frames"])
    node_in_dim = node_feature_dim(history_frames)
    cfg = MGNConfig(
        hidden_dim=int(mgn_cfg["hidden_dim"]),
        message_passing_steps=int(mgn_cfg["message_passing_steps"]),
        mlp_hidden=int(mgn_cfg["mlp_hidden"]),
        mlp_layers=int(mgn_cfg["mlp_layers"]),
        encoder_layers=int(mgn_cfg["encoder_layers"]),
        decoder_layers=int(mgn_cfg["decoder_layers"]),
        node_in_dim=node_in_dim,
        edge_dim=3,
    )
    model = MeshGraphNet(cfg).to(env.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = int(mgn_cfg["epochs"])
    start_global = 0
    start_epoch = 1
    start_sample_idx = 0
    best_val = float("inf")

    if args.resume:
        ckpt = load_latest(env.ckpt_dir)
        if ckpt is not None:
            recorded_cfg = ckpt.get("model_config")
            if recorded_cfg is not None and recorded_cfg != asdict(cfg):
                raise ValueError(
                    "Checkpoint model_config does not match current config: "
                    f"saved={recorded_cfg} current={asdict(cfg)}"
                )
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_global = int(ckpt.get("global_step", 0))
            start_epoch = int(ckpt.get("next_epoch", ckpt.get("epoch", 1)))
            start_sample_idx = int(ckpt.get("next_sample_idx", ckpt.get("sample_idx", 0)))
            best_val = float(ckpt.get("best_val", ckpt.get("best_loss", float("inf"))))
            _restore_rng_state(ckpt.get("rng_state"))
            print(
                f"[resume] step={start_global} next_epoch={start_epoch} "
                f"next_sample_idx={start_sample_idx} best_val={best_val:.6f}"
            )

    print(f"[train] MGN params: {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"[train] hidden={cfg.hidden_dim} mp_steps={cfg.message_passing_steps} "
        f"mlp_layers={cfg.mlp_layers} history_frames={history_frames} node_in_dim={node_in_dim}"
    )
    print(f"hardware={env.hardware} device={env.device} run_name={env.run_name}")

    stats = None
    if not args.no_normalize:
        sp = stats_path(env.data_dir)
        if sp.exists():
            stats = load_stats(env.data_dir)
            print(f"[normalize] loaded stats from {sp}")
        else:
            print("[normalize] computing stats over train split...")
            stats = compute_stats(env.data_dir, "train")
            save_stats(stats, env.data_dir)
            print(f"[normalize] saved stats to {sp}")
        print(f"  velocity mean={stats.velocity_mean} std={stats.velocity_std}")
        print(f"  pressure mean={stats.pressure_mean:.4f} std={stats.pressure_std:.4f}")
        print(f"  edge_rel mean={stats.edge_rel_mean} std={stats.edge_rel_std}")
        print(f"  edge_dist mean={stats.edge_dist_mean:.4f} std={stats.edge_dist_std:.4f}")

    train_locs = build_split_index(env.data_dir, "train")
    if not train_locs:
        raise RuntimeError("No training examples found")
    frame_counts = np.array([max(loc.n_frames - 1, 0) for loc in train_locs], dtype=np.int64)
    n_samples_per_epoch = int(frame_counts.sum())
    if n_samples_per_epoch == 0:
        raise RuntimeError("No training frame samples found")
    print(f"[data] {len(train_locs)} examples, {n_samples_per_epoch} frame samples/epoch")

    valid_locs = []
    try:
        valid_locs = build_split_index(env.data_dir, "valid")
    except FileNotFoundError:
        print("[val] valid.tfrecord not found; validation loss disabled")

    tb_writer = None if args.no_tb else _tb_writer(env.tb_dir)
    if tb_writer is not None:
        print(f"[tb] logging to {env.tb_dir}")

    lr_init, lr_final = 1e-3, 1e-7
    if args.max_steps is not None:
        schedule_steps = max(int(args.max_steps), 1)
    else:
        schedule_steps = max(num_epochs * n_samples_per_epoch, 1)

    model.train()
    global_step = start_global
    nan_seen = False
    next_epoch = start_epoch
    next_sample_idx = start_sample_idx
    stop_training = args.max_steps is not None and global_step >= args.max_steps
    val_max = int(mgn_cfg.get("val_max_samples", 16))
    val_loss = None

    for epoch in range(start_epoch, num_epochs + 1):
        if stop_training:
            break
        if args.no_shuffle:
            perm = np.arange(len(train_locs), dtype=np.int64)
        else:
            rng = np.random.default_rng((args.seed or 0) + epoch)
            perm = rng.permutation(len(train_locs)).astype(np.int64)

        skip = start_sample_idx if (epoch == start_epoch and start_sample_idx > 0) else 0
        if skip > 0:
            print(f"[resume] epoch {epoch}: skipping {skip}/{n_samples_per_epoch} samples")

        cached_ei = -1
        cached_ex = None
        epoch_completed = True
        for pos, (ei, fr) in enumerate(_epoch_samples(perm, frame_counts)):
            if pos < skip:
                continue
            if stop_training:
                epoch_completed = False
                break
            if ei != cached_ei:
                cached_ex = read_example_at(env.data_dir, "train", train_locs[ei])
                cached_ei = ei
            sample = build_sample(cached_ex, frame=fr, history_frames=history_frames)
            if stats is not None:
                sample = normalize_graph_sample(sample, stats)

            nf, ei_t, ea, tv, tp = to_tensors(sample, env.device)
            if args.noise_std and args.noise_std > 0 and stats is not None:
                vel_start = 4  # one-hot node-type columns
                vel_end = nf.shape[1] - 2  # exclude mesh_pos columns
                noise = (
                    torch.randn(
                        nf.shape[0], vel_end - vel_start, device=nf.device, dtype=nf.dtype
                    )
                    * args.noise_std
                )
                nf[:, vel_start:vel_end] = nf[:, vel_start:vel_end] + noise

            next_epoch, next_sample_idx = _next_position(epoch, pos + 1, n_samples_per_epoch)

            optimizer.zero_grad()
            pred_vel, pred_pres = model(nf, ei_t, ea)
            loss = model.loss(pred_vel, pred_pres, tv, tp)
            if torch.isnan(loss):
                nan_seen = True
                print("[WARN] NaN loss; skipping step")
                continue

            lr = lr_for_step(global_step, schedule_steps, lr_init, lr_final)
            for group in optimizer.param_groups:
                group["lr"] = lr

            loss.backward()
            optimizer.step()
            global_step += 1

            if tb_writer is not None:
                tb_writer.add_scalar("train/loss", loss.item(), global_step)
                tb_writer.add_scalar("train/lr", lr, global_step)
                if global_step % 20 == 0:
                    tb_writer.flush()
            if global_step % 20 == 0:
                print(
                    f"epoch={epoch} step={global_step} pos={pos + 1}/{n_samples_per_epoch} "
                    f"loss={loss.item():.6f} lr={lr:.2e}"
                )

            is_best = False
            if args.save_every > 0 and global_step % args.save_every == 0:
                state = {
                    "global_step": global_step,
                    "next_epoch": next_epoch,
                    "next_sample_idx": next_sample_idx,
                    "epoch": next_epoch,  # back-compat alias
                    "sample_idx": next_sample_idx,
                    "best_val": best_val,
                    "best_loss": best_val,
                    "model_config": asdict(cfg),
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": _capture_rng_state(),
                }
                save_checkpoint(state, env.ckpt_dir, epoch=next_epoch, is_best=is_best)

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                epoch_completed = pos + 1 >= n_samples_per_epoch
                break

        # Validation / best-checkpoint selection at epoch end (only if the
        # epoch was actually completed, not cut short by --max-steps).
        hit_step_cap_mid_epoch = (
            args.max_steps is not None
            and global_step >= args.max_steps
            and next_sample_idx != 0
        )
        if epoch_completed and valid_locs and not hit_step_cap_mid_epoch:
            val_loss = evaluate_valid_loss(
                model,
                env.data_dir,
                valid_locs,
                history_frames,
                stats,
                env.device,
                max_examples=val_max,
            )
            if val_loss is not None:
                print(f"epoch={epoch} val_loss={val_loss:.6f}")
                if tb_writer is not None:
                    tb_writer.add_scalar("val/loss", val_loss, epoch)
                    tb_writer.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    state = {
                        "global_step": global_step,
                        "next_epoch": next_epoch,
                        "next_sample_idx": next_sample_idx,
                        "epoch": next_epoch,
                        "sample_idx": next_sample_idx,
                        "best_val": best_val,
                        "best_loss": best_val,
                        "model_config": asdict(cfg),
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "rng_state": _capture_rng_state(),
                    }
                    save_checkpoint(state, env.ckpt_dir, epoch=next_epoch, is_best=True)

    # Final checkpoint (never clobbers best.pt).
    final_state = {
        "global_step": global_step,
        "next_epoch": next_epoch,
        "next_sample_idx": next_sample_idx,
        "epoch": next_epoch,
        "sample_idx": next_sample_idx,
        "best_val": best_val,
        "best_loss": best_val,
        "model_config": asdict(cfg),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "rng_state": _capture_rng_state(),
    }
    ckpt_path = save_checkpoint(final_state, env.ckpt_dir, epoch=next_epoch, is_best=False)
    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()
        print(f"[tb] closed {env.tb_dir}")
    print(
        f"[train] done. steps={global_step} best_val={best_val:.6f} "
        f"last_val={val_loss if val_loss is not None else 'n/a'} nan={nan_seen}"
    )
    print(f"  checkpoint={ckpt_path}")
    print(f"  tb_logs={env.tb_dir}")


if __name__ == "__main__":
    main()
