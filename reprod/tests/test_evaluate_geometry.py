#!/usr/bin/env python3
"""Tests for the mesh geometry evaluator."""

import sys
import unittest
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_geometry import evaluate_meshes, score_point_clouds


class EvaluateGeometryTest(unittest.TestCase):
    def test_identical_mesh_is_exact_identity(self) -> None:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.7)
        result = evaluate_meshes(mesh, mesh.copy(), samples=4_096, seed=123, workers=1)

        self.assertTrue(result["identical_normalized_geometry"])
        self.assertEqual(result["selected"]["yaw_degrees"], 0.0)
        self.assertEqual(result["selected"]["chamfer_distance"], 0.0)
        for score in result["selected"]["f1"].values():
            self.assertEqual(score["precision"], 1.0)
            self.assertEqual(score["recall"], 1.0)
            self.assertEqual(score["f1"], 1.0)

    def test_tighter_threshold_cannot_improve_f1(self) -> None:
        first = trimesh.creation.box(extents=(1.0, 0.7, 0.4))
        second = trimesh.creation.icosphere(subdivisions=2)
        result = evaluate_meshes(
            first,
            second,
            samples=4_096,
            seed=5,
            yaw_degrees=(0.0,),
            workers=1,
        )
        f1_scores = result["selected"]["f1"]
        self.assertGreaterEqual(f1_scores["0.1"]["f1"], f1_scores["0.05"]["f1"])

    def test_point_cloud_identity(self) -> None:
        points = trimesh.creation.icosphere(subdivisions=1).vertices
        result = score_point_clouds(points, points.copy(), workers=1)
        self.assertEqual(result["chamfer_distance"], 0.0)
        self.assertTrue(all(item["f1"] == 1.0 for item in result["f1"].values()))


if __name__ == "__main__":
    unittest.main()
