"""CPU evaluation of ZPressor++ MVSplat/pixelSplat, using their RE10K settings.

Reference conventions: dcharatan/diff-gaussian-rasterization-modified
1250c420ebb945f0dce9945086e22faab9157c92. This is a forward-only CPU
implementation, not a bit-exact CUDA benchmark.
"""

import ctypes
import math
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
import torch
from e3nn.o3 import spherical_harmonics
from torch.nn.functional import normalize


@cache
def _library():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp) / "splat.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source),
                        "-o", str(library)], check=True)
        lib = ctypes.CDLL(str(library))
    array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.blend.argtypes = [ctypes.c_int, ctypes.c_int, array, array]
    lib.blend.restype = None
    lib.blend_weights.argtypes = [*lib.blend.argtypes, ctypes.c_int, indices, indices, array]
    lib.blend_weights.restype = ctypes.c_int
    return lib


def _compositor():
    return _library().blend


def _colors(coefficients, direction, *, clamp=True):
    degree = min(math.isqrt(coefficients.shape[-1]) - 1, 3)
    xyz = normalize(direction, dim=-1)
    basis = spherical_harmonics(list(range(degree + 1)), xyz * xyz.new_tensor([-1, 1, -1]),
                               normalize=False, normalization="integral")
    if degree == 3:
        # The modified rasterizer uses z, not y, in this one coefficient.
        x, _, z = xyz.unbind(-1)
        basis[:, 14] = math.sqrt(105 / (16 * math.pi)) * z * (z.square() - x.square())
    colors = 0.5 + torch.einsum("nd,ncd->nc", basis, coefficients[:, :, :basis.shape[1]])
    return colors.clamp_min(0) if clamp else colors


def _tangents(k):
    # ZPressor uses a symmetric frustum spanning the angle between opposite edges.
    edges = k.new_tensor([[0, .5, 1], [1, .5, 1], [.5, 0, 1], [.5, 1, 1]])
    rays = normalize(edges @ k.inverse().T, dim=-1)
    cosine = (rays[::2] * rays[1::2]).sum(-1)
    return (0.5 * cosine.clamp(-1, 1).acos()).tan()


def _screen_splats(means, cov, harmonics, opacity, c2w, k, side, *, return_ids=False, clamp=True):
    world_to_camera = c2w.inverse()[:3]
    rotation = world_to_camera[:, :3]
    camera = means @ rotation.T + world_to_camera[:, 3]
    # The CUDA frustum test uses only z > 0.2 after near normalization.
    visible = (camera[:, 2] > 0.2) & (opacity >= 1 / 255)
    camera = camera[visible]
    depth = camera[:, 2:]
    tangent = _tangents(k)
    focal = side / (2 * tangent)
    centers = camera[:, :2] * focal / (depth + 1e-7) + (side - 1) / 2
    slope = (camera[:, :2] / depth).clamp(-1.3 * tangent, 1.3 * tangent)
    jacobian = (focal / depth)[..., None] * (rotation[:2] - slope[..., None] * rotation[2])
    projected = jacobian @ cov[visible] @ jacobian.transpose(-1, -2)
    covariance = projected[:, (0, 0, 1), (0, 1, 1)] + k.new_tensor([.3, 0, .3])
    colors = _colors(harmonics[visible], means[visible] - c2w[:3, 3], clamp=clamp)
    splats = torch.cat((centers, covariance, opacity[visible, None], colors), dim=1)
    order = torch.argsort(depth[:, 0], stable=True)
    rows = splats[order].contiguous().numpy()
    if return_ids:
        return rows, torch.nonzero(visible).flatten()[order].numpy()
    return rows


@torch.inference_mode()
def render(data, side=224):
    """Return one square uint8 RGB image per target camera, on black."""
    near, far = float(data["near"]), float(data["far"])
    if not (0 < near < far and side > 0):
        raise ValueError("Invalid near/far or output size")
    arrays = [torch.as_tensor(data[key], device="cpu", dtype=torch.float32)
              for key in ("means", "covariances", "harmonics", "opacities", "target_c2w", "target_k")]
    means, cov, harmonics, opacity, cameras, intrinsics = arrays
    n = len(means)
    if (means.shape != (n, 3) or cov.shape != (n, 3, 3) or opacity.shape != (n,)
            or harmonics.shape[:2] != (n, 3) or harmonics.ndim != 3
            or harmonics.shape[-1] not in (1, 4, 9, 16, 25)
            or cameras.shape != (len(intrinsics), 4, 4) or intrinsics.shape[1:] != (3, 3)):
        raise ValueError("Invalid Gaussian or camera shapes")
    if any(not a.isfinite().all() for a in arrays) or (opacity > 1).any() or (opacity < 0).any():
        raise ValueError("Invalid Gaussian or camera values")
    scale = 1 / near
    cameras = cameras.clone()
    cameras[:, :3, 3] *= scale
    means = means * scale
    cov = cov * (scale ** 2)
    # Only the upper triangle is passed to the reference rasterizer.
    cov = cov.triu() + cov.triu(1).transpose(-1, -2)
    images = []
    for pose, k in zip(cameras, intrinsics):
        splats = _screen_splats(means, cov, harmonics, opacity, pose, k, side)
        if not np.isfinite(splats).all():
            raise ValueError("Non-finite screen projection")
        image = np.zeros((side, side, 4), dtype=np.float32)
        image[:, :, 3] = 1
        _compositor()(len(splats), side, splats, image)
        images.append(np.rint(image[:, :, :3].clip(0, 1) * 255).astype(np.uint8))
    return np.stack(images)
