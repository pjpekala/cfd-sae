"""Sparse autoencoder for post-hoc interpretability of MGN node embeddings.

Follows arXiv:2507.16069 (Hu & Liu, IJCAI 2025 XAI workshop):
  - Trained on the FROZEN MGN node embeddings h_i (pre-decoder latent).
  - encoder: z = ReLU((h - b_dec) W_enc + b_enc)          (paper Eq. 4)
  - decoder: h_hat = z W_dec + b_dec                      (paper Eq. 5)
  - rows (dictionary atoms) of W_dec constrained to unit L2 norm after
    initialization AND after every optimizer step.
  - loss: ||h_hat - h||_2^2 + lambda * ||z||_1 per sample (paper Eq. 6),
    averaged over the mini-batch.
This matches the paper's "sparse feature dictionary" semantics, where each
decoder row w_k is a unit-norm atom and activating z_k shifts the embedding
along w_k.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass
class SAEConfig:
    input_dim: int
    expansion: int = 8
    lambda_l1: float = 3.0e-4


if nn is not None:

    class SparseAutoencoder(nn.Module):
        def __init__(self, cfg: SAEConfig) -> None:
            super().__init__()
            self.cfg = cfg
            hidden = cfg.input_dim * cfg.expansion
            self.encoder = nn.Linear(cfg.input_dim, hidden)  # W_enc, b_enc
            self.decoder = nn.Linear(hidden, cfg.input_dim, bias=False)  # W_dec
            # Paper Eq. 4/5 shared centering bias b_dec.
            self.b_dec = nn.Parameter(torch.zeros(cfg.input_dim))
            # Dictionary atoms start at unit norm (paper: re-norm after init).
            self.normalize_decoder()

        def normalize_decoder(self) -> None:
            """Constrain decoder rows to unit L2 norm (dictionary atoms).

            ``decoder.weight`` has shape ``[input_dim, hidden]``; each atom is
            a column (equivalently a row of W_dec in paper notation).
            """
            with torch.no_grad():
                w = self.decoder.weight  # [input_dim, hidden]
                norms = w.norm(dim=0, keepdim=True).clamp_min(1e-8)
                self.decoder.weight.copy_(w / norms)

        def encode(self, x: "torch.Tensor") -> "torch.Tensor":
            return torch.relu(self.encoder(x - self.b_dec))

        def decode(self, z: "torch.Tensor") -> "torch.Tensor":
            return self.decoder(z) + self.b_dec

        def forward(self, x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            z = self.encode(x)
            recon = self.decode(z)
            return recon, z

        def loss_from_outputs(
            self, x: "torch.Tensor", recon: "torch.Tensor", z: "torch.Tensor"
        ) -> "torch.Tensor":
            """Equation 6 given an already-computed forward pass."""
            recon_loss = ((recon - x) ** 2).sum(dim=-1).mean()
            l1 = z.abs().sum(dim=-1).mean()
            return recon_loss + self.cfg.lambda_l1 * l1

        def loss(self, x: "torch.Tensor") -> "torch.Tensor":
            """Per-sample Eq. 6 averaged over the batch.

            ``mean_b( ||h_hat_b - h_b||_2^2 + lambda * ||z_b||_1 )``. Using the
            vector norms (sums over feature/latent dims) keeps the effective
            sparsity weight identical to the paper's formula.
            """
            recon, z = self.forward(x)
            return self.loss_from_outputs(x, recon, z)

    @torch.no_grad()
    def init_b_dec_from_data(model: "SparseAutoencoder", mean: "torch.Tensor") -> None:
        """Initialize ``b_dec`` to the empirical mean of training embeddings."""
        if mean.shape[0] != model.cfg.input_dim:
            raise ValueError(
                f"b_dec init mean dim {mean.shape[0]} != model input {model.cfg.input_dim}"
            )
        model.b_dec.data.copy_(mean.to(device=model.b_dec.device, dtype=model.b_dec.dtype))

else:

    class SparseAutoencoder:  # type: ignore[no-redef]
        def __init__(self, cfg: SAEConfig) -> None:
            self.cfg = cfg

        def forward(self, x):
            return x, x

        def loss(self, x):
            return x.sum() * 0.0

    def init_b_dec_from_data(model, mean):  # type: ignore[no-redef]
        return None


def load_trained_sae(sae_ckpt_dir: Path) -> tuple["SparseAutoencoder", dict]:
    """Load the SAE checkpoint selected for downstream analysis.

    Preference order: ``best_val.pt`` (early-stopping selection), ``best.pt``
    (fixed-epoch/no-val or alias), then the latest ``epoch_*.pt``. Accepts a
    directory or an explicit checkpoint file. Architecture dims are derived
    from the checkpoint's encoder weight ``[hidden, input_dim]`` so callers
    never hardcode them. Old checkpoints saved before ``b_dec`` existed load
    with ``b_dec = 0``.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required to load SAE checkpoints")
    from src.utils.checkpoint import load_checkpoint_file, load_latest

    path = Path(sae_ckpt_dir)
    ckpt = None
    if path.is_file():
        ckpt = load_checkpoint_file(path)
    else:
        for name in ("best_val.pt", "best.pt"):
            candidate = path / name
            if candidate.exists():
                ckpt = load_checkpoint_file(candidate)
                break
        if ckpt is None:
            ckpt = load_latest(path)
    if ckpt is None:
        raise FileNotFoundError(f"No SAE checkpoint in {sae_ckpt_dir}.")
    state = ckpt["model_state"]
    enc_w = state["encoder.weight"]
    hidden, input_dim = int(enc_w.shape[0]), int(enc_w.shape[1])
    if input_dim == 0 or hidden % input_dim != 0:
        raise RuntimeError(f"Cannot infer expansion from encoder weight {tuple(enc_w.shape)}")
    sae = SparseAutoencoder(SAEConfig(input_dim=input_dim, expansion=hidden // input_dim))
    missing, unexpected = sae.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected SAE checkpoint keys: {unexpected}")
    missing_required = [k for k in missing if k != "b_dec"]
    if missing_required:
        raise RuntimeError(f"Missing SAE checkpoint keys: {missing_required}")
    if "b_dec" in missing:
        import sys

        print(
            "[sae] checkpoint predates b_dec; using b_dec=0",
            file=sys.stderr,
        )
    sae.eval()
    return sae, ckpt
