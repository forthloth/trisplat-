"""Numerical checks for the CPU ZPressor++ renderer, independent of weights."""

import unittest

import numpy as np
import torch

from scripts.repro.render_zp_cpu import _colors, render


def scene(points):
    n = len(points)
    return {
        "means": torch.tensor(points, dtype=torch.float32),
        "covariances": torch.zeros(n, 3, 3),
        "harmonics": torch.zeros(n, 3, 25),
        "opacities": torch.full((n,), 0.8),
        "target_c2w": torch.eye(4)[None],
        "target_k": torch.tensor([[[1., 0, .5], [0, 1., .5], [0, 0, 1.]]]),
        "near": 1., "far": 10.,
    }


class CpuRendererTest(unittest.TestCase):
    def test_pixel_center_and_perspective_covariance(self):
        data = scene([[.75, 4, 3.5]])
        data["target_c2w"][0, :3] = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2], [1, 0, 0, 3]])
        data["target_k"][0, 1, 1] = 2 / 3
        data["covariances"][0] = torch.diag(torch.tensor([.002, .008, .001]))
        pixels = render(data, side=24)
        # Camera-space (.5, -.25, 2), focal lengths (24, 16).
        # The world-to-pixel Jacobian rows are (0, -3, 12) and (8, 1, 0).
        cov = np.array([[.516, -.024], [-.024, .436]])
        xy = np.indices((24, 24))[::-1] - np.array([17.5, 9.5])[:, None, None]
        power = -.5 * np.einsum("ihw,ij,jhw->hw", xy, np.linalg.inv(cov), xy)
        alpha = .8 * np.exp(power)
        expected = np.rint(255 * .5 * np.where(alpha < 1 / 255, 0, alpha))
        np.testing.assert_array_equal(pixels[0, :, :, 0], expected)

    def test_front_to_back_and_near_units(self):
        data = scene([[0, 0, 1.], [0, 0, 4.], [0, 0, 1.5]])
        data["near"], data["far"] = 2., 2.5
        data["target_c2w"][0, 2, 3] = .7
        data["opacities"][:] = torch.tensor([1., .75, .5])
        # First culled (z / near = .15), then red at .5 and blue at .75.
        # The far value doesn't clip the reference renderer's RGB pass.
        rgb = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        data["harmonics"][:, :, 0] = (rgb - .5) / .2820947918
        pixels = render(data, side=17)
        np.testing.assert_allclose(pixels[0, 8, 8], [127.5, 0, 95.625], atol=.51)

    def test_translation_and_scale(self):
        data = scene([[.25, 0, 1.]])
        data["target_c2w"] = torch.eye(4).repeat(3, 1, 1)
        data["target_c2w"][:, 0, 3] = torch.tensor([0., .25, .5])
        data["target_k"] = data["target_k"].repeat(3, 1, 1)
        data["covariances"][0] = torch.eye(3) * .001
        pixels = render(data, side=33)
        np.testing.assert_array_equal(pixels[:, 16, :, 0].argmax(1), [24, 16, 8])
        data["near"] *= 2
        data["far"] *= 2
        data["means"] *= 2
        data["target_c2w"][:, :3, 3] *= 2
        data["covariances"] *= 4
        np.testing.assert_array_equal(pixels, render(data, side=33))
        data["opacities"].zero_()
        self.assertFalse(render(data, side=33).any())

    def test_modified_harmonic_convention(self):
        sh = torch.zeros(1, 3, 25)
        sh[0, :, 16:] = 10
        sh[0, 0, 3] = sh[0, 1, 14] = sh[0, 2, 0] = 1
        color = _colors(sh, torch.tensor([[0., 0., 1.]]))
        np.testing.assert_allclose(color, [[.5 - .48860251, .5 + 1.44530572, .5 + .28209479]], atol=1e-6)
