"""Unit tests for the Phase-5 paper-fidelity fixes.

Run with:  uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.data import cylinder_flow as cf
from src.models.mgn import MeshGraphNet, MGNConfig
from src.models.sae import SAEConfig, SparseAutoencoder, init_b_dec_from_data, load_trained_sae


def make_example(n_nodes: int = 6, n_frames: int = 5, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mesh_pos = rng.normal(size=(n_nodes, 2)).astype(np.float32)
    node_type = rng.choice(np.array([0, 4, 5, 6]), size=n_nodes).astype(np.int32)
    # Valid triangles over the n_nodes vertices (assumes n_nodes >= 3).
    cells = []
    for i in range(0, n_nodes - 2):
        cells.append([i, i + 1, i + 2])
    cells_arr = np.asarray(cells, dtype=np.int32)
    # Give velocity components distinct scales/offsets to catch count bugs.
    velocity = rng.normal(size=(n_frames, n_nodes, 2)).astype(np.float32)
    velocity[..., 0] = velocity[..., 0] * 3.0 + 1.5
    velocity[..., 1] = velocity[..., 1] * 0.25 - 2.0
    pressure = (rng.normal(size=(n_frames, n_nodes)) * 5.0 + 10.0).astype(np.float32)
    return {
        "mesh_pos": mesh_pos,
        "node_type": node_type,
        "cells": cells_arr,
        "pressure": pressure,
        "velocity": velocity,
    }


class TestDataStats(unittest.TestCase):
    def test_compute_stats_matches_bruteforce(self):
        examples = [make_example(n_nodes=5, n_frames=4, seed=1),
                    make_example(n_nodes=7, n_frames=3, seed=2)]
        with mock.patch.object(cf, "split_reader", return_value=iter(examples)):
            stats = cf.compute_stats(Path("."), "train")

        vel = np.concatenate([ex["velocity"].reshape(-1, 2) for ex in examples]).astype(np.float64)
        pres = np.concatenate([ex["pressure"].reshape(-1) for ex in examples]).astype(np.float64)
        rels, dists = [], []
        for ex in examples:
            ei = cf._edges_from_cells(ex["cells"])
            rel = ex["mesh_pos"][ei[1]] - ex["mesh_pos"][ei[0]]
            rels.append(rel.astype(np.float64))
            dists.append(np.linalg.norm(rel, axis=1, keepdims=True).astype(np.float64))
        rel = np.concatenate(rels)
        dist = np.concatenate(dists)

        np.testing.assert_allclose(stats.velocity_mean, vel.mean(axis=0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            stats.velocity_std, vel.std(axis=0, ddof=0), rtol=1e-5, atol=1e-5
        )
        self.assertAlmostEqual(stats.pressure_mean, float(pres.mean()), places=4)
        self.assertAlmostEqual(stats.pressure_std, float(pres.std(ddof=0)), places=4)
        np.testing.assert_allclose(stats.edge_rel_mean, rel.mean(axis=0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            stats.edge_rel_std, rel.std(axis=0, ddof=0), rtol=1e-5, atol=1e-5
        )
        self.assertAlmostEqual(stats.edge_dist_mean, float(dist.mean()), places=4)
        self.assertAlmostEqual(stats.edge_dist_std, float(dist.std(ddof=0)), places=4)
        self.assertEqual(stats.n_examples, 2)
        self.assertEqual(stats.n_nodes_total, 12)

    def test_history_features_constant_width_and_padding(self):
        ex = make_example(n_nodes=5, n_frames=10, seed=3)
        h = cf.DEFAULT_HISTORY_FRAMES
        self.assertEqual(h, 6)
        self.assertEqual(cf.node_feature_dim(h), 4 + 2 * h + 2)
        s0 = cf.build_sample(ex, frame=0, history_frames=h)
        self.assertEqual(s0.node_features.shape, (5, 18))
        # Near the start, frame 0 is repeated h times.
        hist_block = s0.node_features[:, 4:16].reshape(5, h, 2)
        for k in range(h):
            np.testing.assert_allclose(hist_block[:, k, :], ex["velocity"][0])
        # Mid trajectory uses frames frame-h+1 .. frame in order.
        frame = 8
        s8 = cf.build_sample(ex, frame=frame, history_frames=h)
        hist8 = s8.node_features[:, 4:16].reshape(5, h, 2)
        for k in range(h):
            np.testing.assert_allclose(hist8[:, k, :], ex["velocity"][frame - h + 1 + k])
        # Last valid frame is n_frames - 2.
        s_last = cf.build_sample(ex, frame=8, history_frames=h)
        np.testing.assert_allclose(s_last.target_velocity, ex["velocity"][9])

    def test_normalize_graph_sample_normalizes_all_history_columns(self):
        ex = make_example(n_nodes=5, n_frames=10, seed=4)
        h = 6
        s = cf.build_sample(ex, frame=8, history_frames=h)
        stats = cf.NormalizationStats(
            velocity_mean=np.array([1.0, -2.0], dtype=np.float32),
            velocity_std=np.array([2.0, 4.0], dtype=np.float32),
            pressure_mean=10.0,
            pressure_std=5.0,
            mesh_pos_min=np.array([-1.0, -1.0], dtype=np.float32),
            mesh_pos_max=np.array([1.0, 1.0], dtype=np.float32),
            edge_rel_mean=np.zeros(2, dtype=np.float32),
            edge_rel_std=np.ones(2, dtype=np.float32),
            edge_dist_mean=0.0,
            edge_dist_std=1.0,
        )
        ns = cf.normalize_graph_sample(s, stats)
        raw_hist = s.node_features[:, 4:16].reshape(5, h, 2)
        mean = np.tile(stats.velocity_mean, (5, h, 1))
        std = np.tile(stats.velocity_std, (5, h, 1))
        expected = ((raw_hist - mean) / std).reshape(5, 12)
        np.testing.assert_allclose(ns.node_features[:, 4:16], expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            ns.target_velocity, (s.target_velocity - stats.velocity_mean) / stats.velocity_std
        )


class TestRecordIndex(unittest.TestCase):
    def _write_tfrecord(self, path: Path, examples: list[dict]) -> None:
        from tfrecord.writer import TFRecordWriter

        writer = TFRecordWriter(str(path))
        try:
            for ex in examples:
                datum = {
                    key: (np.ascontiguousarray(ex[key]).tobytes(), "byte")
                    for key in ("mesh_pos", "node_type", "cells", "pressure", "velocity")
                }
                writer.write(datum)
        finally:
            writer.close()

    def test_index_roundtrip_and_cache(self):
        examples = [make_example(n_nodes=5, n_frames=4, seed=5),
                    make_example(n_nodes=6, n_frames=3, seed=6)]
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            self._write_tfrecord(data_dir / "train.tfrecord", examples)
            locs = cf.build_split_index(data_dir, "train", use_cache=False)
            self.assertEqual(len(locs), 2)
            self.assertEqual([loc.n_frames for loc in locs], [4, 3])
            self.assertEqual([loc.n_nodes for loc in locs], [5, 6])
            # Cached load returns identical metadata.
            locs_cached = cf.build_split_index(data_dir, "train", use_cache=True)
            self.assertEqual(locs, locs_cached)
            # Reading at indexed offsets decodes identical arrays.
            for loc, expected in zip(locs, examples):
                got = cf.read_example_at(data_dir, "train", loc)
                np.testing.assert_array_equal(got["velocity"], expected["velocity"])
                np.testing.assert_array_equal(got["pressure"], expected["pressure"])
            # split_reader order agrees with index order.
            streamed = list(cf.split_reader(data_dir, "train"))
            self.assertEqual(len(streamed), 2)
            for got, expected in zip(streamed, examples):
                np.testing.assert_array_equal(got["velocity"], expected["velocity"])


class TestMGN(unittest.TestCase):
    def _batch(self, n_nodes=5, n_edges=12):
        torch = __import__("torch")
        rng = np.random.default_rng(7)
        nf = torch.as_tensor(rng.normal(size=(n_nodes, 18)).astype("float32"))
        src = np.arange(n_edges) % n_nodes
        dst = (np.arange(n_edges) + 1) % n_nodes
        ei = torch.as_tensor(np.stack([src, dst], axis=0), dtype=torch.long)
        ea = torch.as_tensor(rng.normal(size=(n_edges, 3)).astype("float32"))
        return torch, nf, ei, ea

    def test_defaults_and_shapes(self):
        cfg = MGNConfig()
        self.assertEqual(cfg.message_passing_steps, 9)
        self.assertEqual(cfg.mlp_layers, 3)
        self.assertEqual(cfg.node_in_dim, 18)
        cfg = MGNConfig(hidden_dim=8, mlp_hidden=8, message_passing_steps=3)
        model = MeshGraphNet(cfg)
        torch, nf, ei, ea = self._batch()
        vel, pres = model(nf, ei, ea)
        self.assertEqual(tuple(vel.shape), (5, 2))
        self.assertEqual(tuple(pres.shape), (5,))
        h = model.node_embeddings(nf, ei, ea)
        self.assertEqual(tuple(h.shape), (5, 8))

    def test_edge_update_recurrence_matches_equation2(self):
        cfg = MGNConfig(hidden_dim=8, mlp_hidden=8, message_passing_steps=3)
        model = MeshGraphNet(cfg)
        torch, nf, ei, ea = self._batch()
        got = model.node_embeddings(nf, ei, ea)
        with torch.no_grad():
            h_node = model.node_encoder(nf)
            h_edge = model.edge_encoder(ea)
            for _ in range(cfg.message_passing_steps):
                edge_in = torch.cat([h_edge, h_node[ei[0]], h_node[ei[1]]], dim=-1)
                h_edge = h_edge + model.edge_mlp(edge_in)
                agg = torch.zeros(nf.shape[0], h_edge.shape[1], dtype=h_edge.dtype)
                agg = agg.index_add(0, ei[1], h_edge)
                h_node = h_node + model.node_mlp(torch.cat([h_node, agg], dim=-1))
        torch.testing.assert_close(got, h_node)

    def test_loss_matches_paper_eq3_weighting(self):
        cfg = MGNConfig(hidden_dim=4, mlp_hidden=4, message_passing_steps=1)
        model = MeshGraphNet(cfg)
        torch = __import__("torch")
        n = 4
        pv = torch.zeros(n, 2)
        pp = torch.zeros(n)
        tv = torch.zeros(n, 2)
        tp = torch.zeros(n)
        # One node has unit velocity error in one component -> per-node sum/N = 1/N.
        pv[0, 0] = 1.0
        self.assertAlmostEqual(float(model.loss(pv, pp, tv, tp)), 1.0 / n, places=6)
        pv.zero_()
        pp[0] = 1.0
        self.assertAlmostEqual(float(model.loss(pv, pp, tv, tp)), 1.0 / n, places=6)
        # Both a velocity component and pressure error -> 2/N (no 0.5 factor).
        pv[0, 0] = 1.0
        self.assertAlmostEqual(float(model.loss(pv, pp, tv, tp)), 2.0 / n, places=6)


class TestSAE(unittest.TestCase):
    def setUp(self):
        cfg = SAEConfig(input_dim=4, expansion=2, lambda_l1=0.5)
        self.model = SparseAutoencoder(cfg)

    def test_decoder_atoms_unit_norm_after_init_and_normalize(self):
        import torch

        w = self.model.decoder.weight.detach()
        norms = w.norm(dim=0)
        torch.testing.assert_close(norms, torch.ones_like(norms))
        with torch.no_grad():
            self.model.decoder.weight.mul_(3.0)
        self.model.normalize_decoder()
        norms = self.model.decoder.weight.detach().norm(dim=0)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_b_dec_in_encoder_and_decoder(self):
        import torch

        torch.manual_seed(0)
        b = torch.tensor([0.5, -1.0, 2.0, 0.25])
        with torch.no_grad():
            self.model.b_dec.copy_(b)
        x = b + torch.tensor([[1.0, -1.0, 0.5, 2.0]])
        z = self.model.encode(x)
        expected_z = torch.relu(self.model.encoder(x - b))
        torch.testing.assert_close(z, expected_z)
        recon = self.model.decode(z)
        torch.testing.assert_close(recon, self.model.decoder(z) + b)

    def test_loss_uses_per_sample_norms(self):
        import torch

        x = torch.zeros(2, 4)
        recon = torch.ones(2, 4)
        z = torch.ones(2, 8)
        loss = self.model.loss_from_outputs(x, recon, z)
        # recon: per-sample squared L2 norm = 4 -> mean 4
        # l1: per-sample L1 norm = 8 -> lambda*8 = 4
        self.assertAlmostEqual(float(loss), 8.0, places=6)

    def test_init_b_dec_and_loader_tolerant_of_missing_b_dec(self):
        import torch

        model = SparseAutoencoder(SAEConfig(input_dim=4, expansion=2))
        init_b_dec_from_data(model, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        torch.testing.assert_close(model.b_dec.detach(), torch.tensor([1.0, 2.0, 3.0, 4.0]))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state = {k: v for k, v in model.state_dict().items() if k != "b_dec"}
            torch.save({"model_state": state}, d / "epoch_0001.pt")
            loaded, _ = load_trained_sae(d)
            self.assertEqual(loaded.cfg.expansion, 2)
            torch.testing.assert_close(loaded.b_dec.detach(), torch.zeros(4))


class TestSAEBatching(unittest.TestCase):
    def test_iter_row_batches_covers_all_rows_once_and_shuffles(self):
        from scripts.train_sae import iter_row_batches

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sizes = [5, 7, 3, 10, 4]
            paths = []
            offset = 0
            for idx, n in enumerate(sizes):
                ids = np.arange(offset, offset + n, dtype=np.float32).reshape(n, 1)
                arr = np.concatenate([ids, np.full((n, 2), idx, dtype=np.float32)], axis=1)
                p = d / f"f{idx}.npy"
                np.save(p, arr)
                paths.append(p)
                offset += n
            total = sum(sizes)
            batch_size = 4
            rng = np.random.default_rng(123)
            batches = list(iter_row_batches(paths, batch_size, rng, block_target=8))
            self.assertEqual(sum(b.shape[0] for b in batches), total)
            self.assertTrue(all(b.shape[0] <= batch_size for b in batches))
            self.assertEqual(len(batches), int(np.ceil(total / batch_size)))
            ids = np.concatenate([b[:, 0] for b in batches])
            np.testing.assert_array_equal(np.sort(ids), np.arange(total, dtype=np.float32))
            # Deterministic given seed.
            rng2 = np.random.default_rng(123)
            batches2 = list(iter_row_batches(paths, batch_size, rng2, block_target=8))
            for b1, b2 in zip(batches, batches2):
                np.testing.assert_array_equal(b1, b2)
            # Rows are shuffled (at least first batch not sorted) and blocks mix files.
            self.assertFalse(np.array_equal(batches[0][:, 0], np.arange(batch_size)))
            mixed = any(len(np.unique(b[:, 2])) > 1 for b in batches)
            self.assertTrue(mixed)


class TestAnalysisScores(unittest.TestCase):
    def test_incremental_scores_match_bruteforce_global_histograms(self):
        from scripts.analyze import compute_salient_scores_incremental

        rng = np.random.default_rng(0)
        z_all = np.maximum(0.0, rng.normal(size=(37, 6))).astype(np.float64)
        z_all[:, 2] = 0.0  # constant latent (zero variance) -> entropy 0
        batches = [z_all[:10], z_all[10:25], z_all[25:]]
        bins = 7
        scores = compute_salient_scores_incremental(batches, bins=bins)

        expected_var = z_all.var(axis=0)
        expected_abs = np.abs(z_all).mean(axis=0)
        expected_ent = np.zeros(6)
        for d in range(6):
            lo, hi = float(z_all[:, d].min()), float(z_all[:, d].max())
            if hi > lo:
                hist, _ = np.histogram(z_all[:, d], bins=bins, range=(lo, hi))
                p = hist / z_all.shape[0]
                p = p[p > 0]
                expected_ent[d] = -(p * np.log(p)).sum()
        np.testing.assert_allclose(scores["variance"], expected_var, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(scores["mean_abs"], expected_abs, rtol=1e-10)
        np.testing.assert_allclose(scores["entropy"], expected_ent, rtol=1e-10, atol=1e-12)
        self.assertEqual(scores["entropy"][2], 0.0)


class TestResumeAndSelection(unittest.TestCase):
    def test_load_trained_sae_prefers_best_val_over_latest(self):
        import torch

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            model = SparseAutoencoder(SAEConfig(input_dim=4, expansion=2))
            with torch.no_grad():
                model.b_dec.fill_(7.0)
            torch.save({"model_state": model.state_dict(), "val": "best_val"}, d / "best_val.pt")
            other = SparseAutoencoder(SAEConfig(input_dim=4, expansion=2))
            with torch.no_grad():
                other.b_dec.fill_(-3.0)
            torch.save({"model_state": other.state_dict(), "val": "latest"}, d / "epoch_0009.pt")
            loaded, ckpt = load_trained_sae(d)
            self.assertEqual(ckpt["val"], "best_val")
            torch.testing.assert_close(loaded.b_dec.detach(), torch.full((4,), 7.0))

    def test_split_train_val_no_val_returns_all(self):
        from scripts.train_sae import split_train_val

        paths = [Path(f"f{i}.npy") for i in range(4)]
        tr, va = split_train_val(paths, val_frac=0.25, seed=1, no_val=True)
        self.assertEqual(tr, paths)
        self.assertEqual(va, [])
        tr2, va2 = split_train_val(paths, val_frac=0.0, seed=1, no_val=False)
        self.assertEqual(tr2, paths)
        self.assertEqual(va2, [])

    def test_resume_config_checks_only_critical_dotted_keys(self):
        from src.config import assert_resume_config_compatible, write_resolved_config
        from src.env import get_env

        with tempfile.TemporaryDirectory() as td:
            env = get_env(hardware="macbook", run_name="r", stage="mgn", base_dir=Path(td))
            cfg1 = {"mgn": {"hidden_dim": 128, "epochs": 1, "mlp_layers": 3}, "batch_size": 1}
            write_resolved_config(env, cfg1, stage="mgn")
            cfg2 = {"mgn": {"hidden_dim": 128, "epochs": 50, "mlp_layers": 3}, "batch_size": 8}
            assert_resume_config_compatible(
                env.run_dir,
                cfg2,
                "mgn",
                ("mgn.hidden_dim", "mgn.mlp_layers"),
            )
            cfg3 = {"mgn": {"hidden_dim": 64, "epochs": 50, "mlp_layers": 3}, "batch_size": 8}
            with self.assertRaises(ValueError):
                assert_resume_config_compatible(
                    env.run_dir,
                    cfg3,
                    "mgn",
                    ("mgn.hidden_dim", "mgn.mlp_layers"),
                )


if __name__ == "__main__":
    unittest.main()
