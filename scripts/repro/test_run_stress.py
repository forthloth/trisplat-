"""Run with .venv/bin/python -m unittest scripts.repro.test_run_stress."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.repro import run_stress as stress


class StressTest(unittest.TestCase):
    spec = stress.read(stress.ROOT / "assets/repro_cases.json")

    def test_paired_splits(self):
        for count in range(48, 281):
            plans = stress.plans("example", count, self.spec)
            short, target = plans["short"]
            wide, dense = plans["wide"][0], plans["dense"][0]
            self.assertEqual(len(set(target)), 3)
            self.assertEqual((wide[0], wide[-1]), (0, count - 1))
            self.assertLess(set(wide), set(dense))
            self.assertTrue(short[0] < min(target) < max(target) < short[-1])
            for label, (ctx, heldout) in plans.items():
                self.assertEqual(len(ctx), 12 if label == "dense" else 6)
                self.assertEqual(ctx, sorted(set(ctx)))
                self.assertEqual(heldout, target)
                self.assertTrue(set(ctx).isdisjoint(target))

    def test_dimming_tail_omitted(self):
        plans = stress.plans("c9c30723d7c54793", 276, self.spec)
        self.assertEqual(plans["wide"][0][-1], 239)
        self.assertEqual(plans["dense"][0][-1], 239)

    def test_extrapolation_directions(self):
        for scene, count, expected in [
            ("c48f19e2ffa52523", 279, [176, 98, 0]),
            ("fea544b472e9abd1", 279, [112, 186, 278]),
        ]:
            ctx, target = stress.plans(scene, count, self.spec)["extrapolate"]
            self.assertEqual(target, expected)
            self.assertTrue(all(t < ctx[0] or t > ctx[-1] for t in target))

    def test_pose_metrics_in_first_view_coordinates(self):
        poses = np.stack([np.eye(4)] * 2)
        poses[1, 0, 3] = 1
        poses[1, :2, :2] = [[0, -1], [1, 0]]
        prediction = np.stack([np.eye(4)] * 2)
        prediction[1, 0, 3] = 0.6
        target = np.eye(4)
        target[0, 3] = 1.25
        meta = {"context_c2w_normalized": poses, "target_c2w_normalized": [target],
                "context_indices": [0, 32], "pose_norm_scale": 3.0}
        with patch.object(stress, "read", return_value=prediction):
            result = stress.pose_metrics(stress.DEST, meta)
        self.assertAlmostEqual(result["rotation_span_deg"], 90)
        self.assertAlmostEqual(result["pose_translation_mean"], 0.2)
        self.assertAlmostEqual(result["pose_rotation_deg_mean"], 45)
        self.assertEqual(result["target_nearest_distance"], [0.25])
