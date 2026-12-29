#!/usr/bin/env python3
"""Phase-3 SAE training entrypoint (resumable, paper-faithful).

Loads the extracted frozen MGN node embeddings (chunked .npy) and trains a
sparse autoencoder per arXiv:2507.16069:
  - encoder: z = ReLU((h - b_dec) W_enc + b_enc)     (Eq. 4)
  - decoder: h_hat = z W_dec + b_dec                 (Eq. 5)
  - decoder dictionary atoms unit-L2-normalized after init and every step
  - loss: per-sample ||h_hat - h||_2^2 + lambda * ||z||_1   (Eq. 6)
  - expansion kappa=8, lambda=3e-4, batch size 128, Adam, early stopping on
    held-out validation reconstruction loss.

Run:
    uv run python scripts/train_sae.py --hardware macbook \
        --run-name myrun --epochs 25
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.cli import add_common_args
from src.config import (
    assert_resume_config_compatible,
    load_hardware_config,
    write_resolved_config,
    write_run_metadata,
)
from src.env import get_env
from src.models.sae import SAEConfig, SparseAutoencoder, init_b_dec_from_data
from src.utils.checkpoint import load_latest, save_checkpoint
from src.utils.seed import set_seed

CRITICAL_SAE_KEYS: tuple[str, ...] = ("sae.expansion", "sae.lambda_l1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAE (phase-3).")
    add_common_args(parser, include_resume=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Global step cap (smoke).")
    parser.add_argument(
        "--mgn-run",
        default=None,
        help="Run name whose embeddings to use (default: this run-name).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "valid", "test"],
        help="Which extracted split to train the SAE on (paper uses test).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of embedding files held out for early-stopping validation.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after this many epochs without val-loss improvement.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=1,
        help="Minimum epochs before early-stopping can trigger.",
    )
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Disable early-stopping; train on all files for fixed --epochs.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=200,
        help="Checkpoint every N global steps (in addition to epoch end).",
    )
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging.")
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


def load_embedding_paths(embed_dir: Path, split: str) -> list[Path]:
    d = embed_dir / split
    if not d.exists():
        raise FileNotFoundError(
            f"No embeddings at {d}. Run extract_embeddings.py --split {split} first."
        )
    paths = sorted(d.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy files in {d}.")
    return paths


def split_train_val(
    paths: list[Path], val_frac: float, seed: int, no_val: bool = False
) -> tuple[list[Path], list[Path]]:
    """Deterministic train/val file split (by file, not rows)."""
    if no_val or val_frac <= 0 or len(paths) < 2:
        return list(paths), []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(paths))
    n_val = int(round(len(paths) * val_frac))
    n_val = min(max(n_val, 1), len(paths) - 1)
    val_idx = set(int(i) for i in perm[:n_val])
    train = [p for j, p in enumerate(paths) if j not in val_idx]
    val = [p for j, p in enumerate(paths) if j in val_idx]
    return train, val


def iter_row_batches(
    paths: list[Path],
    batch_size: int,
    rng: np.random.Generator,
    block_target: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield shuffled row mini-batches covering every row exactly once.

    Files are visited in random order; rows are accumulated into blocks of
    ~``block_target`` rows (always > batch_size), the block's rows are shuffled
    together with any carried-over remainder, full batches of ``batch_size``
    are emitted, and the remainder is carried into the next block. The final
    flush may yield one smaller batch.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n_paths = len(paths)
    if n_paths == 0:
        return
    if block_target is None:
        block_target = max(batch_size, 16384)
    block_target = max(int(block_target), batch_size)

    pending_parts: list[np.ndarray] = []
    pending_rows = 0

    def _emit_full(data: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None]:
        order = rng.permutation(data.shape[0])
        data = data[order]
        n_full = (data.shape[0] // batch_size) * batch_size
        batches = [data[s : s + batch_size] for s in range(0, n_full, batch_size)]
        leftover = data[n_full:] if n_full < data.shape[0] else None
        return batches, leftover

    for file_idx in rng.permutation(n_paths):
        arr = np.load(paths[int(file_idx)])
        pending_parts.append(arr.astype("float32", copy=False))
        pending_rows += int(arr.shape[0])
        if pending_rows >= block_target:
            data = np.concatenate(pending_parts, axis=0)
            pending_parts = []
            pending_rows = 0
            batches, leftover = _emit_full(data)
            for batch in batches:
                yield batch
            if leftover is not None:
                pending_parts.append(leftover)
                pending_rows = int(leftover.shape[0])

    if pending_rows > 0:
        data = np.concatenate(pending_parts, axis=0)
        order = rng.permutation(data.shape[0])
        data = data[order]
        for s in range(0, data.shape[0], batch_size):
            yield data[s : s + batch_size]


def compute_embedding_mean(paths: list[Path]) -> np.ndarray:
    """Per-feature mean over the training embeddings (for b_dec init)."""
    total: np.ndarray | None = None
    n = 0
    for p in paths:
        arr = np.load(p, mmap_mode="r")
        if total is None:
            total = np.zeros(arr.shape[1], dtype="float64")
        total += np.asarray(arr, dtype="float64").sum(axis=0)
        n += int(arr.shape[0])
    if total is None or n == 0:
        raise ValueError("No embedding rows to compute mean.")
    return (total / n).astype("float32")


@torch.no_grad()
def evaluate_val(
    model: "torch.nn.Module",
    val_paths: list[Path],
    device: str,
    max_files: int = 50,
) -> float:
    """Mean reconstruction MSE over a deterministic subsample of val files."""
    model.eval()
    if not val_paths:
        model.train()
        return float("inf")
    n_pick = min(max_files, len(val_paths))
    idxs = np.linspace(0, len(val_paths) - 1, n_pick).astype(int) if n_pick > 1 else [0]
    total, n = 0.0, 0
    for idx in idxs:
        x = torch.as_tensor(np.load(val_paths[int(idx)]).astype("float32"), device=device)
        recon, _ = model(x)
        total += float(((recon - x) ** 2).mean().item()) * x.shape[0]
        n += x.shape[0]
    model.train()
    return total / max(n, 1)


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
    except Exception as exc:  # pragma: no cover
        print(f"[resume] WARNING: could not restore RNG state: {exc}")


def main() -> None:
    args = parse_args()
    env = get_env(
        hardware=args.hardware,
        run_name=args.run_name,
        stage="sae",
        seed=args.seed,
        base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    if args.resume and env.run_name_generated:
        raise ValueError("--resume requires an explicit --run-name.")

    config = load_hardware_config(env.root, env.hardware)
    sae_cfg_dict = config.setdefault("sae", {})
    sae_cfg_dict.setdefault("expansion", 8)
    sae_cfg_dict.setdefault("lambda_l1", 3.0e-4)
    sae_cfg_dict.setdefault("batch_size", 128)
    sae_cfg_dict.setdefault("lr", 1e-4)
    sae_cfg_dict.setdefault("epochs", 1)
    if args.epochs is not None:
        sae_cfg_dict["epochs"] = args.epochs

    if args.resume:
        assert_resume_config_compatible(env.run_dir, config, "sae", CRITICAL_SAE_KEYS)

    set_seed(args.seed)

    write_resolved_config(env, config, stage="sae")
    _ = write_run_metadata(env, vars(args), config, stage="sae")

    embed_dir = env.embed_root / (args.mgn_run or env.run_name)
    paths = load_embedding_paths(embed_dir, args.split)
    train_paths, val_paths = split_train_val(
        paths, args.val_frac, seed=args.seed, no_val=args.no_val
    )
    print(
        f"[sae] embeddings={embed_dir} files={len(paths)} (split={args.split}) "
        f"train={len(train_paths)} val={len(val_paths)}"
    )

    first = np.load(train_paths[0], mmap_mode="r")
    input_dim = int(first.shape[1])

    sae_cfg = SAEConfig(
        input_dim=input_dim,
        expansion=int(sae_cfg_dict["expansion"]),
        lambda_l1=float(sae_cfg_dict["lambda_l1"]),
    )
    model = SparseAutoencoder(sae_cfg).to(env.device)
    lr = float(sae_cfg_dict["lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch = 1
    start_batch_idx = 0
    global_step = 0
    best_loss = float("inf")
    best_val = float("inf")
    best_val_step = 0
    epochs_since_improve = 0
    stopped_early = False
    sae_ckpt_dir = env.sae_ckpt_dir
    sae_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        # Avoid loading a stale best artifact from an earlier run with the
        # same run-name after a fresh training start.
        for stale in ("best_val.pt", "best.pt"):
            (sae_ckpt_dir / stale).unlink(missing_ok=True)

    if args.resume:
        ckpt = load_latest(sae_ckpt_dir)
        if ckpt is not None:
            missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
            if unexpected or any(k != "b_dec" for k in missing):
                raise RuntimeError(
                    f"SAE checkpoint incompatible: missing={missing} unexpected={unexpected}"
                )
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("next_epoch", 1))
            start_batch_idx = int(ckpt.get("next_batch_idx", 0))
            global_step = int(ckpt.get("global_step", 0))
            best_loss = float(ckpt.get("best_loss", float("inf")))
            best_val = float(ckpt.get("best_val", float("inf")))
            best_val_step = int(ckpt.get("best_val_step", 0))
            epochs_since_improve = int(ckpt.get("epochs_since_improve", 0))
            _restore_rng_state(ckpt.get("rng_state"))
            print(
                f"[resume] step={global_step} next_epoch={start_epoch} "
                f"next_batch_idx={start_batch_idx} best_val={best_val:.6f}"
            )
    else:
        mean = torch.as_tensor(
            compute_embedding_mean(train_paths), dtype=torch.float32, device=env.device
        )
        init_b_dec_from_data(model, mean)

    tb_writer = None if args.no_tb else _tb_writer(env.tb_dir)
    if tb_writer is not None:
        print(f"[tb] logging to {env.tb_dir}")

    batch_size = int(sae_cfg_dict["batch_size"])
    model.train()
    max_epochs = int(sae_cfg_dict["epochs"])
    next_epoch = start_epoch
    next_batch_idx = start_batch_idx
    stop_training = args.max_steps is not None and global_step >= args.max_steps
    using_val = not args.no_val and bool(val_paths)

    def make_ck() -> dict:
        return {
            "global_step": global_step,
            "next_epoch": next_epoch,
            "next_batch_idx": next_batch_idx,
            "best_loss": best_loss,
            "best_val": best_val,
            "best_val_step": best_val_step,
            "epochs_since_improve": epochs_since_improve,
            "sae_config": {
                "input_dim": sae_cfg.input_dim,
                "expansion": sae_cfg.expansion,
                "lambda_l1": sae_cfg.lambda_l1,
            },
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": _capture_rng_state(),
        }

    def save_sae(is_best: bool, tag: str | None = None, epoch_arg: int | None = None) -> None:
        ck = make_ck()
        save_checkpoint(
            ck,
            sae_ckpt_dir,
            epoch=epoch_arg if epoch_arg is not None else max(next_epoch, 1),
            is_best=is_best,
        )
        if tag is not None:
            torch.save(ck, sae_ckpt_dir / f"{tag}.pt")

    for epoch in range(start_epoch, max_epochs + 1):
        if stop_training:
            break
        if (
            using_val
            and epoch > args.min_epochs
            and epochs_since_improve >= args.patience
        ):
            print(
                f"[sae] already reached early-stop patience before epoch {epoch} "
                f"(epochs_since_improve={epochs_since_improve})"
            )
            stopped_early = True
            break
        rng = np.random.default_rng((args.seed or 0) * 1_000_003 + epoch)
        skip_batches = start_batch_idx if (epoch == start_epoch and start_batch_idx > 0) else 0
        batches = iter_row_batches(train_paths, batch_size, rng)
        for batch_idx, batch in enumerate(batches):
            if batch_idx < skip_batches:
                continue
            if stop_training:
                break

            next_epoch = epoch
            next_batch_idx = batch_idx + 1

            x = torch.as_tensor(batch, dtype=torch.float32, device=env.device)
            optimizer.zero_grad()
            recon, z = model(x)
            loss = model.loss_from_outputs(x, recon, z)
            if torch.isnan(loss):
                print("[WARN] NaN loss; skipping step")
                continue
            loss.backward()
            optimizer.step()
            # Paper constraint: re-normalize decoder atoms to unit L2 after each step.
            model.normalize_decoder()

            global_step += 1
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss", loss.item(), global_step)
                tb_writer.add_scalar("train/l1", float(z.abs().mean().item()), global_step)
                if global_step % 20 == 0:
                    tb_writer.flush()
            if global_step % 20 == 0:
                print(f"epoch={epoch} step={global_step} loss={loss.item():.6f}")

            if loss.item() < best_loss:
                best_loss = float(loss.item())
            if args.save_every > 0 and global_step % args.save_every == 0:
                save_sae(is_best=False)

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

        if stop_training:
            break

        # Completed the epoch normally.
        next_epoch = epoch + 1
        next_batch_idx = 0
        if using_val:
            val_mse = evaluate_val(model, val_paths, env.device)
            print(f"epoch={epoch} val_mse={val_mse:.6f}")
            if tb_writer is not None:
                tb_writer.add_scalar("val/mse", val_mse, epoch)
                tb_writer.flush()
            if val_mse < best_val:
                best_val = val_mse
                best_val_step = global_step
                epochs_since_improve = 0
                save_sae(is_best=True, tag="best_val")
            else:
                epochs_since_improve += 1
            if (
                epoch >= args.min_epochs
                and epochs_since_improve >= args.patience
            ):
                print(
                    f"[sae] early stop: no val improvement for {epochs_since_improve} epochs "
                    f"(best_val={best_val:.6f} @ step {best_val_step})"
                )
                stopped_early = True
        save_sae(is_best=False, epoch_arg=next_epoch)
        if stopped_early:
            break

    # Save the exact resumable end-of-training state. Best-validation weights
    # stay in best_val.pt / best.pt and are selected by load_trained_sae(); the
    # resumable epoch_*.pt checkpoint is never overwritten with older weights.
    final_ck = make_ck()
    save_checkpoint(
        final_ck,
        sae_ckpt_dir,
        epoch=max(next_epoch, 1),
        is_best=False,
    )
    if not using_val:
        torch.save(final_ck, sae_ckpt_dir / "best.pt")

    best_val_path = sae_ckpt_dir / "best_val.pt"
    if using_val and best_val_path.exists():
        selected_path = best_val_path
    elif (sae_ckpt_dir / "best.pt").exists():
        selected_path = sae_ckpt_dir / "best.pt"
    else:
        selected_path = sae_ckpt_dir
    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()
        print(f"[tb] closed {env.tb_dir}")
    print(
        f"[sae] done. steps={global_step} best_train_loss={best_loss:.6f} "
        f"best_val={best_val:.6f} early_stop={stopped_early}"
    )
    print(f"  selected_weights={selected_path}")
    print(f"  ckpt_dir={sae_ckpt_dir}")
    print(f"  tb_logs={env.tb_dir}")


if __name__ == "__main__":
    main()
