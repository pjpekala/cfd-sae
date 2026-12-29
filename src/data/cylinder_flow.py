"""Cylinder flow dataset loader for the MGN/SAE pipeline.

The DeepMind ``cylinder_flow`` TFRecords store each trajectory as one
``tf.train.Example`` whose features are *packed byte blobs* (not scalar
feature lists). The decoded layout (verified against the local shards) is::

    mesh_pos  float32  [N, 2]       node coordinates
    node_type int32    [N]          node category codes (observed: {0,4,5,6})
    cells     int32    [C, 3]       triangular mesh (C triangles)
    pressure  float32  [T, N]       T frames of scalar pressure
    velocity  float32  [T, N, 2]    T frames of (vx, vy)

Important: ``N`` (node count) and ``T`` (frame count) vary *per example and
per split* (e.g. train=1876, valid=1896, test=1923 nodes). Nothing in the
loader or model may assume a fixed ``N`` -- every example is its own graph.

All decoding goes through :func:`decode_one`, which validates the packed
shapes and fails fast with a key-level message rather than emitting silently
garbled tensors.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

try:
    import tfrecord
except Exception:  # pragma: no cover - dependency guard
    tfrecord = None  # type: ignore[assignment]

SPLITS: tuple[str, ...] = ("train", "valid", "test")

# Node-type codes observed across all splits. One-hot is built over the
# *observed* set, never hardcoded, so a new code in a future shard won't
# silently collapse into the wrong bucket.
OBSERVED_NODE_TYPES: tuple[int, ...] = (0, 4, 5, 6)

# MeshGraphNets (Pfaff et al. 2020) uses 6 history frames; the paper adopts
# the original MGN hyperparameter configuration (§4.2).
DEFAULT_HISTORY_FRAMES = 6


def node_feature_dim(history_frames: int = DEFAULT_HISTORY_FRAMES) -> int:
    """Input width of node features: node-type one-hot + history + mesh_pos."""
    if history_frames < 1:
        raise ValueError(f"history_frames must be >= 1, got {history_frames}")
    return len(OBSERVED_NODE_TYPES) + 2 * history_frames + 2


class CylinderFlowError(Exception):
    """Raised when a record's schema is malformed or inconsistent."""


def split_path(data_dir: Path, split: str) -> Path:
    if split not in SPLITS:
        choices = ", ".join(SPLITS)
        raise ValueError(f"Invalid split '{split}'. Expected one of: {choices}")
    return data_dir / f"{split}.tfrecord"


def ensure_split_exists(data_dir: Path, split: str) -> Path:
    path = split_path(data_dir, split)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing TFRecord for split '{split}': {path}. Run scripts/download_data.sh first."
        )
    return path


def _require_tfrecord() -> None:
    if tfrecord is None:
        raise RuntimeError(
            "The 'tfrecord' package is required to read the dataset. "
            "Install dependencies with `uv sync`."
        )


def _unpack_bytes(buf: bytes, dtype: np.dtype, name: str) -> np.ndarray:
    try:
        arr = np.frombuffer(buf, dtype=dtype)
    except Exception as exc:  # pragma: no cover
        raise CylinderFlowError(f"Field '{name}' could not be unpacked as {dtype}: {exc}") from exc
    if arr.size == 0:
        raise CylinderFlowError(f"Field '{name}' decoded to an empty array.")
    return arr


def decode_one(record_bytes: bytes) -> dict[str, np.ndarray]:
    """Decode one raw TFRecord example into named numpy arrays.

    Raises :class:`CylinderFlowError` on any shape inconsistency so bad data
    fails fast with an actionable, key-level message.
    """
    _require_tfrecord()
    from tfrecord.reader import example_pb2

    example = example_pb2.Example()
    try:
        example.ParseFromString(bytes(record_bytes))
    except Exception as exc:
        raise CylinderFlowError(f"Failed to parse TFRecord example: {exc}") from exc

    features = example.features.feature
    missing = [
        k for k in ("mesh_pos", "node_type", "cells", "pressure", "velocity") if k not in features
    ]
    if missing:
        raise CylinderFlowError(
            f"Record missing required fields: {missing}. Found keys: {sorted(features)}"
        )

    def blob(key: str) -> bytes:
        fl = features[key].bytes_list
        if not fl.value:
            raise CylinderFlowError(f"Field '{key}' has no bytes_list value.")
        return fl.value[0]

    mesh_pos = _unpack_bytes(blob("mesh_pos"), np.float32, "mesh_pos")
    node_type = _unpack_bytes(blob("node_type"), np.int32, "node_type")
    cells = _unpack_bytes(blob("cells"), np.int32, "cells")
    pressure = _unpack_bytes(blob("pressure"), np.float32, "pressure")
    velocity = _unpack_bytes(blob("velocity"), np.float32, "velocity")

    if mesh_pos.size % 2 != 0:
        raise CylinderFlowError(f"mesh_pos has {mesh_pos.size} floats (not divisible by 2).")
    n_nodes = mesh_pos.size // 2
    mesh_pos = mesh_pos.reshape(n_nodes, 2)

    if node_type.size != n_nodes:
        raise CylinderFlowError(
            f"node_type length {node_type.size} != mesh_pos node count {n_nodes}."
        )

    if cells.size % 3 != 0:
        raise CylinderFlowError(f"cells has {cells.size} ints (not divisible by 3).")
    n_cells = cells.size // 3
    cells = cells.reshape(n_cells, 3)
    if cells.min() < 0 or cells.max() >= n_nodes:
        raise CylinderFlowError(
            f"cells indices out of range [0,{n_nodes - 1}]: min={cells.min()} max={cells.max()}."
        )

    if pressure.size % n_nodes != 0:
        raise CylinderFlowError(
            f"pressure length {pressure.size} not divisible by node count {n_nodes}."
        )
    n_frames = pressure.size // n_nodes
    pressure = pressure.reshape(n_frames, n_nodes)

    if velocity.size != n_frames * n_nodes * 2:
        raise CylinderFlowError(
            f"velocity length {velocity.size} != T*N*2 ({n_frames}*{n_nodes}*2)."
        )
    velocity = velocity.reshape(n_frames, n_nodes, 2)

    return {
        "mesh_pos": mesh_pos,
        "node_type": node_type,
        "cells": cells,
        "pressure": pressure,
        "velocity": velocity,
    }


def split_reader(
    data_dir: Path,
    split: str,
    max_examples: Optional[int] = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Stream decoded examples from a split's TFRecord.

    ``max_examples`` caps the yield count (used for smoke tests); pass ``None``
    to iterate the whole shard. Variable ``N``/``T`` per example is preserved.
    """
    _require_tfrecord()
    path = ensure_split_exists(data_dir, split)
    reader = tfrecord.tfrecord_iterator(str(path))
    count = 0
    for raw in reader:
        yield decode_one(raw)
        count += 1
        if max_examples is not None and count >= max_examples:
            break


# ---------------------------------------------------------------------------
# Random-access TFRecord index
# ---------------------------------------------------------------------------
# A TFRecord file is a sequence of records::
#     uint64 length | uint32 crc(length) | data[length] | uint32 crc(data)
# See https://www.tensorflow.org/tutorials/load_data/tfrecord#tfrecord_format
# We only need (offset, length) to seek directly to a record, which lets
# training stream shuffled examples with bounded memory instead of decoding
# the entire split up front.


@dataclass(frozen=True)
class RecordLocation:
    """Location and lightweight shape metadata for one TFRecord example."""

    offset: int
    length: int
    n_frames: int
    n_nodes: int


def scan_record_offsets(path: Path) -> list[tuple[int, int]]:
    """Return ``(data_offset, data_length)`` for every record in *path*."""
    locations: list[tuple[int, int]] = []
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        while handle.tell() < file_size:
            header = handle.read(12)
            if len(header) < 12:
                raise CylinderFlowError(f"Truncated TFRecord header in {path}.")
            length = struct.unpack("<Q", header[:8])[0]
            data_offset = handle.tell()
            if data_offset + length + 4 > file_size:
                raise CylinderFlowError(
                    f"TFRecord record at offset {data_offset} in {path} extends past EOF."
                )
            locations.append((data_offset, int(length)))
            handle.seek(length + 4, 1)  # skip payload + data CRC
    return locations


def read_record_at(path: Path, offset: int, length: int) -> bytes:
    """Read raw record bytes at *offset* with *length*."""
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(length)
    if len(data) != length:
        raise CylinderFlowError(
            f"Short read at offset {offset} in {path}: got {len(data)} of {length} bytes."
        )
    return data


def split_index_path(data_dir: Path, split: str) -> Path:
    return Path(data_dir) / f"{split}_index.json"


def build_split_index(
    data_dir: Path,
    split: str,
    use_cache: bool = True,
) -> list[RecordLocation]:
    """Build (or load cached) random-access index for a split's TFRecord.

    The cache stores the source file size/mtime so it is invalidated if the
    TFRecord is replaced or re-downloaded.
    """
    _require_tfrecord()
    path = ensure_split_exists(data_dir, split)
    stat = path.stat()
    cache_path = split_index_path(data_dir, split)
    if use_cache and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("source_size") == stat.st_size
                and payload.get("source_mtime_ns") == stat.st_mtime_ns
            ):
                return [
                    RecordLocation(
                        offset=int(r["offset"]),
                        length=int(r["length"]),
                        n_frames=int(r["n_frames"]),
                        n_nodes=int(r["n_nodes"]),
                    )
                    for r in payload["records"]
                ]
        except Exception:
            # Corrupt/stale cache: fall through and rebuild.
            pass

    records: list[RecordLocation] = []
    for offset, length in scan_record_offsets(path):
        example = decode_one(read_record_at(path, offset, length))
        # velocity is [T, N, 2]; pressure is [T, N].
        n_frames = int(example["velocity"].shape[0])
        n_nodes = int(example["mesh_pos"].shape[0])
        records.append(
            RecordLocation(offset=offset, length=length, n_frames=n_frames, n_nodes=n_nodes)
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "split": split,
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
                "records": [
                    {
                        "offset": r.offset,
                        "length": r.length,
                        "n_frames": r.n_frames,
                        "n_nodes": r.n_nodes,
                    }
                    for r in records
                ],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return records


def read_example_at(data_dir: Path, split: str, location: RecordLocation) -> dict[str, np.ndarray]:
    """Decode one example at a previously indexed location."""
    path = ensure_split_exists(data_dir, split)
    return decode_one(read_record_at(path, location.offset, location.length))


@dataclass
class GraphSample:
    """A single training sample (one frame window) as dense numpy arrays.

    Edge index uses the MGN convention ``edge_index`` of shape ``[2, E]``.
    """

    node_features: np.ndarray  # [N, F_in]
    edge_index: np.ndarray  # [2, E]
    edge_attr: np.ndarray  # [E, D_edge]
    target_velocity: np.ndarray  # [N, 2]
    target_pressure: np.ndarray  # [N]
    mesh_pos: np.ndarray  # [N, 2]
    node_type: np.ndarray  # [N]
    n_nodes: int = field(init=False)
    n_edges: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_nodes = int(self.node_features.shape[0])
        self.n_edges = int(self.edge_index.shape[1])


def _edges_from_cells(cells: np.ndarray) -> np.ndarray:
    """Build undirected edge index from triangles (3 edges per triangle)."""
    # Triangular faces -> 3 directed edges each, then make undirected.
    edges = np.stack(
        [
            cells[:, 0],
            cells[:, 1],
            cells[:, 1],
            cells[:, 2],
            cells[:, 2],
            cells[:, 0],
        ],
        axis=1,
    ).reshape(-1, 2)
    # Remove duplicates (each shared edge appears twice).
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    # Make undirected bidirectional: add reverse.
    rev = edges[:, ::-1]
    edges = np.concatenate([edges, rev], axis=0)
    edges = edges.T.astype(np.int64)  # [2, E]
    return edges


def build_sample(
    example: dict[str, np.ndarray],
    frame: int,
    history_frames: int = DEFAULT_HISTORY_FRAMES,
) -> GraphSample:
    """Build a next-frame graph sample from an example at ``frame``.

    Predicts frame ``t+1`` from frames ``[t-history+1 .. t]`` velocity, node
    type, and mesh position. Near the start of a trajectory the available
    history is left-padded by repeating the first frame, so the node feature
    width is always constant (``history_frames`` columns of velocity).
    """
    if history_frames < 1:
        raise ValueError(f"history_frames must be >= 1, got {history_frames}")
    mesh_pos = example["mesh_pos"]
    node_type = example["node_type"]
    cells = example["cells"]
    velocity = example["velocity"]
    pressure = example["pressure"]

    n_frames = velocity.shape[0]
    if not 0 <= frame < n_frames - 1:
        raise ValueError(
            f"frame {frame} out of range for {n_frames} frames "
            "(need frame in [0, n_frames-2] to predict t+1)."
        )

    # ----- node features -----
    # One-hot over observed node types (robust to unseen codes).
    n_types = len(OBSERVED_NODE_TYPES)
    type_map = {code: i for i, code in enumerate(OBSERVED_NODE_TYPES)}
    oh = np.zeros((node_type.shape[0], n_types), dtype=np.float32)
    for code, idx in type_map.items():
        oh[node_type == code, idx] = 1.0
    # Unknown codes -> zero vector (handled, not asserted away).

    start = max(0, frame - history_frames + 1)
    hist = velocity[start : frame + 1]  # [<=h, N, 2]
    if hist.shape[0] < history_frames:
        pad = np.repeat(hist[:1], history_frames - hist.shape[0], axis=0)
        hist = np.concatenate([pad, hist], axis=0)
    # Reshape to per-node history: [N, h*2].
    hist_feat = hist.transpose(1, 0, 2).reshape(node_type.shape[0], -1).astype(np.float32)

    node_features = np.concatenate([oh, hist_feat, mesh_pos.astype(np.float32)], axis=1)

    # ----- edges -----
    edge_index = _edges_from_cells(cells)
    # Edge attributes: relative displacement + distance.
    src = mesh_pos[edge_index[0]]
    dst = mesh_pos[edge_index[1]]
    rel = dst - src
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    edge_attr = np.concatenate([rel, dist], axis=1).astype(np.float32)

    return GraphSample(
        node_features=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        target_velocity=velocity[frame + 1].astype(np.float32),
        target_pressure=pressure[frame + 1].astype(np.float32),
        mesh_pos=mesh_pos.astype(np.float32),
        node_type=node_type,
    )


@dataclass
class NormalizationStats:
    """Per-feature normalization statistics, computed over a split."""

    velocity_mean: np.ndarray  # [2]
    velocity_std: np.ndarray  # [2]
    pressure_mean: float
    pressure_std: float
    mesh_pos_min: np.ndarray  # [2]
    mesh_pos_max: np.ndarray  # [2]
    node_type_counts: dict[int, int] = field(default_factory=dict)
    n_examples: int = 0
    n_nodes_total: int = 0
    edge_rel_mean: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))  # [2]
    edge_rel_std: np.ndarray = field(default_factory=lambda: np.ones(2, dtype=np.float32))  # [2]
    edge_dist_mean: float = 0.0
    edge_dist_std: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "velocity_mean": self.velocity_mean.tolist(),
            "velocity_std": self.velocity_std.tolist(),
            "pressure_mean": self.pressure_mean,
            "pressure_std": self.pressure_std,
            "mesh_pos_min": self.mesh_pos_min.tolist(),
            "mesh_pos_max": self.mesh_pos_max.tolist(),
            "node_type_counts": {int(k): int(v) for k, v in self.node_type_counts.items()},
            "n_examples": self.n_examples,
            "n_nodes_total": self.n_nodes_total,
            "edge_rel_mean": self.edge_rel_mean.tolist(),
            "edge_rel_std": self.edge_rel_std.tolist(),
            "edge_dist_mean": float(self.edge_dist_mean),
            "edge_dist_std": float(self.edge_dist_std),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizationStats":
        return cls(
            velocity_mean=np.asarray(data["velocity_mean"], dtype=np.float32),
            velocity_std=np.asarray(data["velocity_std"], dtype=np.float32),
            pressure_mean=float(data["pressure_mean"]),
            pressure_std=float(data["pressure_std"]),
            mesh_pos_min=np.asarray(data["mesh_pos_min"], dtype=np.float32),
            mesh_pos_max=np.asarray(data["mesh_pos_max"], dtype=np.float32),
            node_type_counts={int(k): int(v) for k, v in data["node_type_counts"].items()},
            n_examples=int(data["n_examples"]),
            n_nodes_total=int(data["n_nodes_total"]),
            edge_rel_mean=np.asarray(data.get("edge_rel_mean", [0.0, 0.0]), dtype=np.float32),
            edge_rel_std=np.asarray(data.get("edge_rel_std", [1.0, 1.0]), dtype=np.float32),
            edge_dist_mean=float(data.get("edge_dist_mean", 0.0)),
            edge_dist_std=float(data.get("edge_dist_std", 1.0)),
        )


def _update_moments(
    count: int, mean: np.ndarray, m2: np.ndarray, batch: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    """Chan et al. parallel moments update for a batch of rows.

    ``batch`` is ``[M, K]``; returns updated ``(count, mean[K], m2[K])`` where
    ``m2`` is the sum of squared deviations from the mean.
    """
    n_b = int(batch.shape[0])
    if n_b == 0:
        return count, mean, m2
    batch_mean = batch.mean(axis=0)
    batch_m2 = ((batch - batch_mean) ** 2).sum(axis=0)
    if count == 0:
        return n_b, batch_mean, batch_m2
    n_new = count + n_b
    delta = batch_mean - mean
    new_mean = mean + delta * (n_b / n_new)
    new_m2 = m2 + batch_m2 + (delta**2) * (count * n_b / n_new)
    return n_new, new_mean, new_m2


def compute_stats(
    data_dir: Path,
    split: str,
    max_examples: Optional[int] = None,
) -> NormalizationStats:
    """Compute streaming normalization stats over a split.

    Uses a numerically stable vectorized running mean/std (Chan's parallel
    update) over all velocity vectors and pressures. Mesh bounds and node-type
    histograms are tracked across examples. Safe for variable ``N``/``T`` per
    example.
    """
    v_count = 0
    v_mean = np.zeros(2, dtype=np.float64)
    v_m2 = np.zeros(2, dtype=np.float64)
    p_count = 0
    p_mean = np.zeros(1, dtype=np.float64)
    p_m2 = np.zeros(1, dtype=np.float64)
    m_min = np.full(2, np.inf, dtype=np.float64)
    m_max = np.full(2, -np.inf, dtype=np.float64)
    e_count = 0
    # Columns: edge_rel_x, edge_rel_y, edge_dist
    e_mean = np.zeros(3, dtype=np.float64)
    e_m2 = np.zeros(3, dtype=np.float64)
    type_counts: dict[int, int] = {}
    n_examples = 0
    n_nodes_total = 0

    for ex in split_reader(data_dir, split, max_examples=max_examples):
        vel = ex["velocity"].reshape(-1, 2).astype(np.float64)  # [N*T, 2]
        pres = ex["pressure"].reshape(-1, 1).astype(np.float64)  # [N*T, 1]
        mp = ex["mesh_pos"].astype(np.float64)
        nt = ex["node_type"]

        v_count, v_mean, v_m2 = _update_moments(v_count, v_mean, v_m2, vel)
        p_count, p_mean, p_m2 = _update_moments(p_count, p_mean, p_m2, pres)

        m_min = np.minimum(m_min, mp.min(axis=0))
        m_max = np.maximum(m_max, mp.max(axis=0))
        for code in np.unique(nt).tolist():
            type_counts[int(code)] = type_counts.get(int(code), 0) + int((nt == code).sum())

        edge_index = _edges_from_cells(ex["cells"])
        rel = mp[edge_index[1]] - mp[edge_index[0]]
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        edge_feats = np.concatenate([rel, dist], axis=1)  # [E, 3]
        e_count, e_mean, e_m2 = _update_moments(e_count, e_mean, e_m2, edge_feats)

        n_examples += 1
        n_nodes_total += nt.shape[0]

    if v_count == 0 or p_count == 0:
        raise CylinderFlowError(f"No samples consumed from split '{split}'.")

    eps = 1e-8
    v_std = np.maximum(np.sqrt(v_m2 / v_count), eps).astype(np.float32)
    p_std = max(float(np.sqrt(p_m2[0] / p_count)), eps)
    if e_count > 0:
        e_std = np.maximum(np.sqrt(e_m2 / e_count), eps)
        e_rel_std = e_std[:2].astype(np.float32)
        e_dist_std = float(e_std[2])
    else:
        e_rel_std = np.ones(2, dtype=np.float32)
        e_dist_std = 1.0

    return NormalizationStats(
        velocity_mean=v_mean.astype(np.float32),
        velocity_std=v_std,
        pressure_mean=float(p_mean[0]),
        pressure_std=p_std,
        mesh_pos_min=m_min.astype(np.float32),
        mesh_pos_max=m_max.astype(np.float32),
        node_type_counts=type_counts,
        n_examples=n_examples,
        n_nodes_total=n_nodes_total,
        edge_rel_mean=e_mean[:2].astype(np.float32),
        edge_rel_std=e_rel_std,
        edge_dist_mean=float(e_mean[2]),
        edge_dist_std=float(e_dist_std),
    )


def stats_path(base_dir: Path) -> Path:
    """Shared normalization-stats artifact path (persisted per data root)."""
    return Path(base_dir) / "stats.json"


def save_stats(stats: NormalizationStats, base_dir: Path) -> Path:
    """Persist stats to ``<base_dir>/stats.json`` (atomic write)."""
    from src.utils.io import write_json

    path = stats_path(base_dir)
    write_json(path, stats.to_dict())
    return path


def load_stats(base_dir: Path) -> NormalizationStats:
    """Load previously persisted stats; raise if missing."""
    from src.utils.io import read_json

    path = stats_path(base_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No normalization stats at {path}. Run compute_stats() + save_stats() first."
        )
    return NormalizationStats.from_dict(read_json(path))


def normalize_graph_sample(
    sample: GraphSample,
    stats: NormalizationStats,
    eps: float = 1e-8,
) -> GraphSample:
    """Return a normalized copy of *sample* using *stats* (zero-mean/unit-var)."""
    nf = sample.node_features.copy()
    ea = sample.edge_attr.copy()
    tv = sample.target_velocity.copy()
    tp = sample.target_pressure.copy()

    n_types = len(OBSERVED_NODE_TYPES)
    vel_start = n_types
    pos_start = nf.shape[1] - 2
    hist_width = pos_start - vel_start
    if hist_width <= 0 or hist_width % 2 != 0:
        raise CylinderFlowError(
            f"Unexpected node feature width {nf.shape[1]}: cannot locate velocity history."
        )

    v_std = np.maximum(stats.velocity_std, eps)
    n_hist = hist_width // 2
    v_mean_tiled = np.tile(stats.velocity_mean, n_hist)
    v_std_tiled = np.tile(v_std, n_hist)
    nf[:, vel_start:pos_start] = (nf[:, vel_start:pos_start] - v_mean_tiled) / v_std_tiled

    pos_range = stats.mesh_pos_max - stats.mesh_pos_min
    pos_range = np.maximum(pos_range, eps)
    nf[:, pos_start : pos_start + 2] = (
        nf[:, pos_start : pos_start + 2] - stats.mesh_pos_min
    ) / pos_range

    e_rel_std = np.maximum(stats.edge_rel_std, eps)
    ea[:, 0:2] = (ea[:, 0:2] - stats.edge_rel_mean) / e_rel_std
    ea[:, 2] = (ea[:, 2] - stats.edge_dist_mean) / max(stats.edge_dist_std, eps)

    tv = (tv - stats.velocity_mean) / v_std
    tp = (tp - stats.pressure_mean) / max(stats.pressure_std, eps)

    return GraphSample(
        node_features=nf.astype(np.float32),
        edge_index=sample.edge_index.copy(),
        edge_attr=ea.astype(np.float32),
        target_velocity=tv.astype(np.float32),
        target_pressure=tp.astype(np.float32),
        mesh_pos=sample.mesh_pos.copy(),
        node_type=sample.node_type.copy(),
    )


def denormalize_predictions(
    pred_vel: np.ndarray,
    pred_pres: np.ndarray,
    stats: NormalizationStats,
) -> tuple[np.ndarray, np.ndarray]:
    """Denormalize velocity/pressure predictions back to physical units."""
    v_std = np.maximum(stats.velocity_std, 1e-8)
    vel = pred_vel * v_std + stats.velocity_mean
    pres = pred_pres * max(stats.pressure_std, 1e-8) + stats.pressure_mean
    return vel.astype(np.float32), pres.astype(np.float32)
