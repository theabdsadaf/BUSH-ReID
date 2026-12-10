"""Frame encoding, temporal pooling and masking for the BUSH student."""

import torch


def mask_patches(clips, generator, ratio=0.25):
    batch, _, _, height, width = clips.shape
    if height % 16 or width % 16 or not 0 <= ratio <= 1:
        raise ValueError("Use whole 16-pixel patches and a masking ratio in [0, 1].")
    rows, cols = height // 16, width // 16
    count = rows * cols
    indices = torch.rand(
        batch, count, device=clips.device, generator=generator
    ).argsort(1)
    keep = clips.new_ones(batch, count, dtype=torch.float32)
    keep.scatter_(1, indices[:, : int(count * ratio)], 0)
    grid = keep.reshape(batch, 1, 1, rows, cols)
    return clips * grid.repeat_interleave(16, -2).repeat_interleave(16, -1)


def encode(backbone, clips, chunk=32):
    batch, frames = clips.shape[:2]
    with torch.autocast(
        device_type=clips.device.type, dtype=torch.float16, enabled=clips.is_cuda
    ):
        parts = [
            backbone.forward_features(x)["x_norm_clstoken"]
            for x in clips.flatten(0, 1).split(chunk)
        ]
    return torch.cat(parts).float().reshape(batch, frames, -1).mean(1)
