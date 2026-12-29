from typing import Any

from .decoder import Decoder

# The triangle rasterizer is a CUDA extension. Mesh export and pose inference do not
# instantiate a decoder, so keep those paths importable on CPU/MPS-only machines.
try:
    from .decoder_triangle_splatting_cuda import (
        DecoderTriangleSplattingCUDA,
        DecoderTriangleSplattingCUDACfg,
    )
except ModuleNotFoundError as exc:
    if exc.name != "diff_triangle_rasterization":
        raise
    DECODERS = {}
    DecoderCfg = Any

    def get_decoder(decoder_cfg: DecoderCfg) -> Decoder:
        raise RuntimeError(
            "Triangle color rendering requires the CUDA extension "
            "'diff_triangle_rasterization', which is not installed in this environment."
        )
else:
    DECODERS = {
        "triangle_splatting_cuda": DecoderTriangleSplattingCUDA,
    }
    DecoderCfg = DecoderTriangleSplattingCUDACfg

    def get_decoder(decoder_cfg: DecoderCfg) -> Decoder:
        return DECODERS[decoder_cfg.name](decoder_cfg)
