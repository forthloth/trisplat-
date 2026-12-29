"""Encode normalized ZPressor Gaussians for the interactive Three.js viewer."""

import gzip
import json

import numpy as np
import torch

if __package__:
    from .render_zp_cpu import _colors
else:
    from render_zp_cpu import _colors


def _sample(alpha, limit):
    """Systematic sampling across all anchors, favoring opaque splats."""
    if not 0 < limit < len(alpha):
        return np.arange(len(alpha)), None
    weights = alpha.astype("f8") + alpha.mean() * .5
    p = weights * (limit / weights.sum())
    while (p > 1).any():
        p = np.minimum(p, 1)
        free = p < 1
        p[free] *= (limit - (~free).sum()) / p[free].sum()
    offset = np.random.default_rng(42).random()
    ids = np.searchsorted(np.cumsum(p), np.arange(limit) + offset)
    return ids, p[ids].astype("f4")


@torch.inference_mode()
def pack_splats(folder, dest, limit=0):
    """Write gzip-compressed XYZ uint16, Cholesky float16, then sRGB+alpha uint8."""
    info = json.loads((folder / "info.json").read_text())
    data = torch.load(folder / "gaussians.pt", map_location="cpu", weights_only=True)
    n = info["gaussians"]
    scale = float(info["unit_scale"])
    clip = 0.2 * float(data["near"]) / scale if scale > 0 else 0
    if n < 1 or limit < 0 or not (clip > 0 and np.isfinite(clip)):
        raise ValueError(f"Invalid count, scale or clipping distance: {folder}")
    means, cov, sh, alpha = (data[k] for k in ("means", "covariances", "harmonics", "opacities"))
    if (means.shape != (n, 3) or cov.shape != (n, 3, 3) or alpha.shape != (n,)
            or sh.ndim != 3 or sh.shape[:2] != (n, 3) or sh.shape[-1] not in (1, 4, 9, 16, 25)
            or not all(np.isfinite(t.numpy()).all() for t in (means, cov, sh, alpha))
            or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError(f"Invalid Gaussian parameters: {folder}")

    # No view can reach the reference compositing cutoff below this opacity.
    active = np.flatnonzero(alpha.numpy() >= 1 / 255)
    if not len(active):
        raise ValueError(f"No visible Gaussians: {folder}")
    ids, probability = _sample(alpha.numpy()[active], limit)
    ids = active[ids]
    positions = means.numpy()[ids] / scale
    covariance = cov.numpy()[ids] / (scale * scale)
    opacity = alpha.numpy()[ids]
    if probability is not None:
        # Preserve approximate integrated opacity. Broaden the footprint as
        # density drops, including the rasterizer's 0.3 px^2 low-pass term.
        gain = 1 / probability
        area = np.maximum(np.sqrt(gain), opacity * gain / .85)
        focal = float(data["target_k"][0, 1, 1]) * info["resolution"]
        blur = .3 * np.sum(positions**2, axis=1) / focal**2
        covariance *= area[:, None, None]
        covariance[:, range(3), range(3)] += ((area - 1) * blur)[:, None]
        opacity *= gain / area

    low = positions.min(axis=0)
    step = np.maximum(np.ptp(positions, axis=0), 1e-8) / 65535
    xyz = np.rint((positions - low) / step).clip(0, 65535).astype("<u2")
    # The reference renderer reads the upper triangle of the covariance.
    symmetric = np.triu(covariance) + np.triu(covariance, 1).transpose(0, 2, 1)
    factor = np.linalg.cholesky(symmetric)
    lower = factor[:, [0, 1, 1, 2, 2, 2], [0, 0, 1, 0, 1, 2]].astype("<f2")
    if not np.isfinite(lower).all():
        raise ValueError(f"Unrepresentable Gaussian shape: {folder}")

    # Freeze SH appearance from the first input camera, the shared world origin.
    rgba = np.empty((len(ids), 4), dtype="u1")
    for start in range(0, len(ids), 65536):
        batch = ids[start:start + 65536]
        rgb = _colors(sh[batch], means[batch]).clamp_max(1).numpy()
        rgba[start:start + len(batch), :3] = np.rint(rgb * 255)
    rgba[:, 3] = np.rint(opacity * 255)
    raw = xyz.tobytes() + lower.tobytes() + rgba.tobytes()
    dest.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
    return {"file": dest.name, "total": n, "count": len(ids), "low": low.tolist(),
            "step": step.tolist(), "clip": clip}
