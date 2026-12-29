"""Synthetic visibility, geometry and fixed-baseline recovery checks."""

import unittest

import numpy as np

from scripts.repro import recovery_evidence as evidence
from scripts.repro import score_recovery as score


class EvidenceTest(unittest.TestCase):
    def test_stereo_rejects_bad_matches_and_negligible_parallax(self):
        # A plane at z=8. A 0.5 translation in normalized units gives a
        # 14-pixel disparity after restoring the 2x dataset length scale.
        pose = np.eye(4)
        pose[:3, 3] = [.25, -.25, 0]
        sources = np.repeat(pose[None], 4, axis=0)
        sources[:, 0, 3] += [.5, -.5, .01, 0]
        sources[3, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        k = [[.5, 0, .5], [0, .5, .5], [0, 0, 1]]
        meta = {"context_c2w_normalized": sources, "target_c2w_normalized": [pose],
                "context_intrinsics_normalized_cropped": [k] * 4,
                "target_intrinsics_normalized_cropped": [k], "pose_norm_scale": 2}
        xy = evidence.XY
        rotated = np.stack((xy[..., 1], evidence.SIDE - 1 - xy[..., 0]), axis=-1)
        uv = np.stack([xy - [14, 0], xy + [14, 0], xy - [.28, 0], rotated])
        valid = np.ones(uv.shape[:-1], dtype=bool)
        valid[0, 60, 70] = False
        uv[0, 60, 71, 1] += 3  # Off epipolar line.
        uv[0, 60, 72, 0] += 28  # Behind the target camera.
        depth = evidence.triangulate(meta, 0, uv, valid)
        np.testing.assert_allclose(depth[:2, 60, 69], [8, 8])
        np.testing.assert_array_equal(depth[0, 60, 70:73], 0)
        np.testing.assert_array_equal(depth[2:], 0)

    def test_rgb_cycle_bounds_and_reversed_flow(self):
        fwd = np.zeros_like(evidence.XY[None])
        fwd[..., 0] = 2
        back = -fwd
        back[0, 10, 12] = 0
        images = np.zeros_like(fwd[..., :1], dtype="u1").repeat(3, axis=-1)
        images[0, 12, 12] = 21
        target = np.zeros_like(images[0])
        uv, valid = evidence.cycle_checks(images, target, fwd, back)
        np.testing.assert_array_equal(uv[0, 11, 10], [12, 11])
        np.testing.assert_array_equal(valid[0, 10:13, 10], [False, True, False])
        self.assertFalse(valid[..., -2:].any())

    def test_consensus_nearest_tie_and_empty(self):
        depths = np.array([[8, 0, 1], [4, 0, 3], [8.5, 0, 3.2], [4.1, 0, 3.4]], dtype="f4")
        match, mean = evidence.consensus(depths)
        np.testing.assert_array_equal(match[:, 0], [False, True, False, True])
        np.testing.assert_array_equal(match.sum(axis=0), [2, 0, 3])
        np.testing.assert_allclose(mean, [4.05, 0, 3.2])

    def test_inclusive_consensus_boundary(self):
        depths = np.array([[1], [1.2]], dtype="f4")
        match, mean = evidence.consensus(depths)
        self.assertEqual(match.sum(), 2)
        np.testing.assert_allclose(mean, [1.1])

    def test_all_view_bits_and_only_two_pixel_references(self):
        match = np.zeros((12, 1, 3), dtype=bool)
        match[[0, 7, 11], 0, 0] = True
        match[11, 0, 1] = True
        uv = np.zeros((12, 1, 3, 2), dtype="f4")
        uv[7, 0, 0] = [121.8, 3.4]
        bits, points = evidence.encode(match, uv)
        np.testing.assert_array_equal(bits, [[1 + 128 + 2048, 2048, 0]])
        np.testing.assert_array_equal(points[0, 0], [[0, 0, 0], [7, 122, 3]])
        np.testing.assert_array_equal(points[0, 1, 1], 255)
        np.testing.assert_array_equal(points[0, 2], 255)


class RegionTest(unittest.TestCase):
    def test_rgb_and_alpha_boundaries(self):
        gt = np.full((3, 3, 3), 255, dtype="u1")
        alpha = np.full((3, 3), .9, dtype="f4")
        z = np.ones_like(alpha)
        self.assertFalse(score.diagnostics(gt - 20, gt, alpha, z)["bad"].any())
        self.assertTrue(score.diagnostics(gt - 21, gt, alpha, z)["bad"].all())
        self.assertTrue(score.diagnostics(gt, gt, alpha - .01, z)["bad"].all())

    def test_four_masks_repair_damage_and_hole_accounting(self):
        source = {"count": np.array([0, 3, 2, 2, 3, 0, 1, 2, 2]),
                  "depth": np.full(9, 2.)}
        base = {"bad": np.arange(9) >= 2,
                "depth": np.array([1, 2, 4, 0, 2, 0, 5, 0, 0]),
                "alpha": np.array([1, 1, 1, 0, 1, 0, 1, 0, 0])}
        labels = score.classify(base, source)
        np.testing.assert_array_equal(labels, [0, 0, 1, 2, 2, 3, 3, 2, 2])

        # Three supported holes gain coverage, two also pass RGB, one also
        # agrees on depth. Improvement on unsupported pixels is kept separate.
        after = {"bad": np.array([0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=bool),
                 "depth": np.array([2, 0, 2, 4, 2, 2, 2, 2, 2]),
                 "alpha": np.array([1, 0, 1, 1, 1, 1, 1, 1, 1]),
                 "mae": np.arange(9)}
        stats = score.region_score(after, labels, base["alpha"] < score.ALPHA, source)
        self.assertEqual(stats["fixedByClass"], [1, 1, 2, 2])
        self.assertEqual(stats["mae"], [.5, 2, 5.5, 5.5])
        self.assertEqual(stats["fixed"], 3)
        self.assertEqual(stats["fixedConsistent"], 2)
        self.assertEqual(stats["broken"], 1)
        self.assertEqual(stats["bad"], 3)
        self.assertEqual(stats["holes"], 1)
        self.assertEqual(stats["holeFixed"], 3)
        self.assertEqual(stats["holeGood"], 2)
        self.assertEqual(stats["holeConsistent"], 1)
