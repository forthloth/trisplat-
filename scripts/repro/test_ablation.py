"""Pairing, metric attribution and scale conventions for the paired study."""

import unittest

import numpy as np
import torch

from scripts.repro import run_ablation as experiment
from scripts.repro.summarize_ablation import LABELS, effects


class AblationTest(unittest.TestCase):
    def test_select_by_id_and_exclude_targets(self):
        def meta(ids):
            return {
                "scene": "test", "context_indices": ids, "target_indices": [1, 3, 5],
                "context_c2w_normalized": ids, "context_intrinsics_normalized_cropped": ids,
                "target_c2w_normalized": [1, 3, 5], "target_intrinsics_normalized_cropped": [1, 3, 5],
            }

        a = meta([0, 4, 10, 14, 18, 22])
        b = meta(list(range(0, 24, 2)))
        self.assertEqual(experiment.check_pair(a, b), [0, 2, 5, 7, 9, 11])
        with self.assertRaises(AssertionError):
            experiment.check_pair(a, {**b, "target_c2w_normalized": [1, 3, 6]})
        with self.assertRaises(ValueError):
            experiment.check_pair(a, meta([0, 1, *range(4, 24, 2)]))

    def test_native_units_follow_point_maps(self):
        def frozen(b, n):
            pose = torch.eye(4).repeat(1, n, 1, 1)
            pose[0, :, 0, 3] = torch.linspace(0, b, n)
            return {"c2w": pose, "local_pts": b, "depths": b, "raw_params": b, "densities": b}

        six, twelve, shared = frozen(2, 6), frozen(3, 12), frozen(3, 6)
        shared["c2w"][0, 2, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        ref6, ref12 = frozen(1, 6)["c2w"], frozen(1, 12)["c2w"]
        rows = experiment.interventions(six, twelve, shared, ref6, ref12, 2, 3)
        self.assertEqual({row[0] for row in rows}, set(LABELS))
        for key, local, poses, scale, reuse in rows:
            if key in ("six", "twelve", "shared", "pose", "fixed"):
                self.assertEqual(scale, 1)
            else:
                self.assertEqual(local["depths"], scale)
                self.assertAlmostEqual(experiment.baseline(poses), scale)
            if reuse:
                self.assertEqual(key, "aligned_" + reuse)
            if key == "rotation":
                torch.testing.assert_close(poses[..., :3, 3], six["c2w"][..., :3, 3])
                torch.testing.assert_close(poses[..., :3, :3], shared["c2w"][..., :3, :3])
            if key == "geometry":
                self.assertEqual((local["local_pts"], local["densities"]), (3, 2))
            if key == "attributes":
                self.assertEqual((local["local_pts"], local["densities"]), (2, 3))
        self.assertEqual(experiment.baseline(shared["c2w"]), 3)
        with self.assertRaises(ValueError):
            experiment.baseline(frozen(0, 6)["c2w"])

    def test_swap_interaction_split_once(self):
        values = {"six": 10, "twelve": 18, "shared": 15, "fixed": 9, "pose": 12}
        parts = effects({k: {"psnr": v} for k, v in values.items()}, "")
        self.assertEqual(parts["interaction"], 4)
        self.assertEqual(parts["pose"], 4)
        self.assertEqual(parts["local"], 1)
        self.assertEqual(parts["extra"], 3)
        np.testing.assert_allclose(sum(parts[k] for k in ("pose", "local", "extra")), parts["delta"])
