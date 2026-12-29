"""Unit tests for the Phase-2 paper analyses (arXiv:2507.16069 §4.4-§5.4).

Run with:  uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analysis import (
    compute_salient_scores_incremental,
    compute_snapshot_scores,
    encode_arrays,
    fit_pca_basis,
    jaccard_index,
    load_or_compute_global_top_k,
    node_vorticity,
    overlap_metrics,
    select_top_eta,
    streaming_salient_scores,
)
from src.models.sae import SAEConfig, SparseAutoencoder


class TestSnapshotAndJaccard(unittest.TestCase):
    def test_snapshot_scores_match_bruteforce(self):
        rng = np.random.default_rng(0)
        z = np.maximum(0.0, rng.normal(size=(23, 5))).astype(np.float64)
        z[:, 2] = 0.0  # constant latent
        bins = 7
        scores = compute_snapshot_scores(z, entropy_bins=bins)

        np.testing.assert_allclose(scores["variance"], z.var(axis=0), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(scores["mean_abs"], np.abs(z).mean(axis=0), rtol=1e-10)
        expected_ent = np.zeros(5)
        for d in range(5):
            lo, hi = float(z[:, d].min()), float(z[:, d].max())
            if hi > lo:
                hist, _ = np.histogram(z[:, d], bins=bins, range=(lo, hi))
                p = hist / z.shape[0]
                p = p[p > 0]
                expected_ent[d] = -(p * np.log(p)).sum()
        np.testing.assert_allclose(scores["entropy"], expected_ent, rtol=1e-10, atol=1e-12)
        self.assertEqual(scores["entropy"][2], 0.0)

    def test_jaccard_and_overlap_metrics(self):
        self.assertAlmostEqual(jaccard_index([1, 2, 3], [2, 3, 4]), 2.0 / 4.0)
        self.assertAlmostEqual(jaccard_index([1, 2], [1, 2]), 1.0)
        self.assertAlmostEqual(jaccard_index([1, 2], [3, 4]), 0.0)
        metrics = overlap_metrics([0, 1, 2], [1, 2, 3])
        self.assertAlmostEqual(metrics["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["recall"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["jaccard"], 0.5)

    def test_select_top_eta_deterministic_and_capped(self):
        scores = np.array([1.0, 3.0, 3.0, 2.0])
        sel = select_top_eta(scores, 2)
        np.testing.assert_array_equal(sel, [1, 2])
        np.testing.assert_array_equal(select_top_eta(scores, 10), [1, 2, 3, 0])
        self.assertEqual(select_top_eta(scores, 0).size, 0)


class TestStreamingScoresPhase2(unittest.TestCase):
    def test_streaming_matches_incremental_scores(self):
        import torch

        torch.manual_seed(1)
        model = SparseAutoencoder(SAEConfig(input_dim=4, expansion=2))
        model.eval()
        rng = np.random.default_rng(42)
        arrays = [rng.normal(size=(r, 4)).astype(np.float32) for r in (5, 3, 7, 4)]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            for i, arr in enumerate(arrays):
                p = d / f"ex00000_fr{i:04d}.npy"
                np.save(p, arr)
                paths.append(p)

            streamed = streaming_salient_scores(
                paths,
                model,
                entropy_bins=6,
                group_files=2,
                row_chunk=3,
            )
            codes = [encode_arrays(model, a) for a in arrays]
            expected = compute_salient_scores_incremental(codes, entropy_bins=6)
            for name in ("variance", "mean_abs", "entropy"):
                np.testing.assert_allclose(
                    streamed[name], expected[name], rtol=1e-5, atol=1e-6
                )
            self.assertEqual(streamed["n_rows"], sum(a.shape[0] for a in arrays))
            self.assertIn("recon_mse", streamed)

    def test_global_top_k_reads_analysis_and_falls_back(self):
        import torch

        torch.manual_seed(2)
        model = SparseAutoencoder(SAEConfig(input_dim=4, expansion=2))
        model.eval()
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            for i in range(2):
                p = d / f"ex00000_fr{i:04d}.npy"
                np.save(p, rng.normal(size=(6, 4)).astype(np.float32))
                paths.append(p)
            analysis = d / "analysis.json"
            analysis.write_text(
                json.dumps(
                    {
                        "split": "test",
                        "top_k_latents": {
                            "variance": [4, 5, 6],
                            "mean_abs": [1, 2, 3],
                            "entropy": [7, 8, 9],
                        },
                    }
                )
            )
            dims = load_or_compute_global_top_k(
                paths,
                model,
                ["variance", "mean_abs", "entropy"],
                k=2,
                analysis_path=analysis,
                split="test",
            )
            np.testing.assert_array_equal(dims["variance"], [4, 5])
            np.testing.assert_array_equal(dims["mean_abs"], [1, 2])
            np.testing.assert_array_equal(dims["entropy"], [7, 8])
            # Wrong split forces streaming fallback with valid latent indices.
            dims2 = load_or_compute_global_top_k(
                paths,
                model,
                ["variance"],
                k=2,
                analysis_path=analysis,
                split="valid",
            )
            self.assertEqual(len(dims2["variance"]), 2)
            self.assertTrue(all(0 <= int(i) < 8 for i in dims2["variance"]))


class TestVorticityAndPCA(unittest.TestCase):
    def test_node_vorticity_solid_body_rotation_and_orientation(self):
        # Unit square split into two triangles; velocity v = (-y, x) has curl 2.
        mesh_pos = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32
        )
        vel = np.stack([-mesh_pos[:, 1], mesh_pos[:, 0]], axis=1).astype(np.float32)
        cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        omega = node_vorticity(mesh_pos, cells, vel)
        np.testing.assert_allclose(omega, 2.0, rtol=1e-5, atol=1e-5)
        # Flipping triangle vertex orientation must not change |curl|.
        cells_flipped = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        omega_flipped = node_vorticity(mesh_pos, cells_flipped, vel)
        np.testing.assert_allclose(omega_flipped, omega, rtol=1e-5, atol=1e-5)

    def test_fit_pca_basis_recovers_dominant_axis_and_mean(self):
        rng = np.random.default_rng(5)
        n = 40
        x = rng.normal(scale=5.0, size=n)
        data = np.stack([x, 0.05 * x + 0.01 * rng.normal(size=n)], axis=1).astype(
            np.float32
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = []
            for i in range(4):
                p = d / f"ex00000_fr{i:04d}.npy"
                np.save(p, data[i * 10 : (i + 1) * 10])
                paths.append(p)
            mean, basis = fit_pca_basis(paths, n_components=1, max_files=4)
            np.testing.assert_allclose(mean, data.mean(axis=0), rtol=1e-5, atol=1e-5)
            self.assertEqual(basis.shape, (2, 1))
            # First principal direction is almost parallel to the x axis.
            self.assertGreater(abs(float(basis[0, 0])), 0.99)

    def test_mesh_top_eta_panel_and_jaccard_plot_render(self):
        from src.visualize import jaccard_plot, mesh_top_eta_panel

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            self.skipTest("matplotlib unavailable")
        fig, ax = plt.subplots()
        pos = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        cells = np.array([[0, 1, 2]], dtype=np.int64)
        mesh_top_eta_panel(ax, pos, cells, np.array([0.1, 0.9, 0.4]), eta=2, title="t")
        plt.close(fig)
        fig = jaccard_plot({"variance": [1.0, 0.5, 0.75]}, frames=[0, 10, 20])
        self.assertEqual(len(fig.axes), 1)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
