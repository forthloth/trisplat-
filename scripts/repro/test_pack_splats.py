"""Check the viewer's binary layout and normalization without pretrained weights."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.repro.pack_splats import pack_splats


class PackSplatsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dest = self.folder / "cloud.bin"
        self.factor = torch.tensor([[1., 0., 0.], [.25, .5, 0.], [-.125, .25, .75]])
        self.data = {
            "means": torch.tensor([[0., 0., 1.], [2., 2., 3.], [-2., 4., 6.], [1., 2., 1.]]),
            "covariances": (self.factor @ self.factor.T).repeat(4, 1, 1),
            "harmonics": torch.zeros(4, 3, 4),
            "opacities": torch.tensor([1., .5, .25, .001]),
            "near": 1., "target_k": torch.eye(3)[None],
        }
        self.data["harmonics"][0, :, 3] = torch.tensor([1., 0., -1.])
        (self.folder / "info.json").write_text(json.dumps({
            "gaussians": 4, "unit_scale": 2., "resolution": 224,
        }))

    def pack(self, limit=0):
        torch.save(self.data, self.folder / "gaussians.pt")
        return pack_splats(self.folder, self.dest, limit)

    def test_normalization_and_binary_layout(self):
        info = self.pack()
        n = info["count"]
        self.assertEqual((info["file"], n, info["total"], info["clip"]), ("cloud.bin", 3, 4, .1))
        raw = gzip.decompress(self.dest.read_bytes())
        self.assertEqual(len(raw), n * 22)
        xyz = np.frombuffer(raw, "<u2", 3 * n).reshape(n, 3) * info["step"] + info["low"]
        np.testing.assert_allclose(xyz, self.data["means"][:n] / 2, atol=2e-5)
        factors = np.frombuffer(raw, "<f2", 6 * n, n * 6).reshape(n, 6)
        expected = (self.factor / 2).numpy()[np.tril_indices(3)]
        np.testing.assert_array_equal(factors, np.tile(expected, (n, 1)))
        rgba = np.frombuffer(raw, "u1", 4 * n, n * 18).reshape(n, 4)
        np.testing.assert_array_equal(rgba[0], [3, 128, 252, 255])
        np.testing.assert_array_equal(rgba[:, 3], [255, 128, 64])

    def test_preview_is_deterministic(self):
        info = self.pack(2)
        first = self.dest.read_bytes()
        self.assertEqual(info["count"], 2)
        self.assertEqual(len(gzip.decompress(first)), 44)
        self.assertEqual(self.pack(2), info)
        self.assertEqual(first, self.dest.read_bytes())

    def test_rejects_invalid_payloads(self):
        for values in ([0., 0., 0., 0.], [.1, .4, 1.1, .1], [.2, .3, float("nan"), 0.]):
            self.data["opacities"] = torch.tensor(values)
            with self.assertRaises(ValueError):
                self.pack()
        self.assertFalse(self.dest.exists())
