"""Input-only camera coverage and fixed-budget checks."""

import unittest

import numpy as np

from scripts.repro.recover_anchors import coverage_slots


class CoverageTest(unittest.TestCase):
    def test_six_distinct_camera_locations(self):
        poses = np.tile(np.eye(4), (12, 1, 1))
        poses[:, 0, 3] = np.repeat(np.arange(6), 2)
        expected = [0, 2, 4, 6, 8, 10]
        self.assertEqual(coverage_slots(poses), expected)
        poses[:, 0, 3] *= 7.5
        poses[:, :3, 3] += [4, -2, 1]
        rotation = np.eye(4)[[2, 0, 1, 3]]
        self.assertEqual(coverage_slots(rotation @ poses), expected)

    def test_pure_turn(self):
        poses = np.tile(np.eye(4), (12, 1, 1))
        angle = np.tile(np.arange(6) * 0.3, 2)
        poses[:, 0, 0] = poses[:, 2, 2] = np.cos(angle)
        poses[:, 0, 2] = np.sin(angle)
        poses[:, 2, 0] = -np.sin(angle)
        self.assertEqual(coverage_slots(poses), list(range(6)))

    def test_reject_extra_camera(self):
        with self.assertRaises(ValueError):
            coverage_slots(np.tile(np.eye(4), (13, 1, 1)))
