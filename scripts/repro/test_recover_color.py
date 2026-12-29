import unittest

import numpy as np
import torch

from scripts.repro.recover_color import BOUND, corrected, fit_dc, project
from scripts.repro.render_zp_cpu import render
from scripts.repro.test_render_zp_cpu import scene


class RefitTest(unittest.TestCase):
    def test_sparse_projection_matches_renderer_and_sorted_ids(self):
        data = scene([[0., 0, 5], [0., 0, -1], [0., 0, 2]])
        data["near"] = 2.
        data["harmonics"][0, 0, 0] = -2
        data["harmonics"][2, 0, 0] = .8
        rgb = render(data, side=17)
        observation, = project(data, data["target_c2w"], data["target_k"], [1], rgb, 17)
        np.testing.assert_array_equal(observation.ids, [2, 0])
        center = observation.weights.getrow(8 * 17 + 8).toarray()
        np.testing.assert_allclose(center, [[.8, .16]], atol=1e-6)
        delta = np.zeros((3, 3), dtype="f4")
        for color in (0., .18):
            delta[0] = color
            delta[2] = -color
            actual = render(corrected(data, delta), side=17)
            residual, _ = observation.residual(delta)
            prediction = (observation.rgb - residual).reshape(actual.shape)
            np.testing.assert_allclose(prediction * 255, actual, atol=.501)

    def test_dc_only_and_noncontributing_points_unchanged(self):
        data = scene([[0., 0, 2], [0., 0, -2], [0., 0, 3]])
        data["opacities"][2] = 0.
        rgb = np.ones((1, 21, 21, 3), dtype=np.uint8) * 255
        observations = project(data, data["target_c2w"], data["target_k"], [1], rgb, 21)
        delta, history = fit_dc(3, observations)
        result = corrected(data, delta)
        self.assertLess(history[-1], history[0])
        np.testing.assert_allclose(delta[0], BOUND)
        np.testing.assert_array_equal(delta[1:], 0)
        for key in ("means", "covariances", "opacities", "target_k", "target_c2w"):
            self.assertTrue(torch.equal(data[key], result[key]))
        self.assertTrue(torch.equal(data["harmonics"][:, :, 1:], result["harmonics"][:, :, 1:]))
        self.assertEqual(torch.count_nonzero(data["harmonics"]), 0)

    def test_no_gradient_for_occluded_background(self):
        data = scene([[0., 0, z] for z in [2, 3, 4, 5]])
        data["opacities"].fill_(1.)
        rgb = render(data, side=17)
        view, = project(data, data["target_c2w"], data["target_k"], [3], rgb, 17)
        weights = view.weights.getrow(8 * 17 + 8).toarray()
        self.assertEqual(weights[0, -1], 0)
        self.assertGreater(weights[0, 0], .98)
