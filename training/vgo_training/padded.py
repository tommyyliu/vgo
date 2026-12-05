"""Radius-normalized compact raster on a fixed, centered, masked canvas."""

import torch
from torch.nn import functional as F

REFERENCE_DIAMETER = 2 / 38


def axis(size, device):
    return (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * (2 / size) - 1


def gather_axis(data, axis_indices, dimension):
    batch, channels, height, width = data.shape
    if dimension == 3:
        index = axis_indices[:, None, None, :].expand(batch, channels, height, -1)
    else:
        index = axis_indices[:, None, :, None].expand(batch, channels, -1, width)
    return data.gather(dimension, index)


def center_pad(states):
    """Keep 38-unit-equivalent stone size and use channel 6 as the board mask."""
    height, width = states.shape[-2:]
    diameter = states[:, 6, 0, 0].float()
    # The existing packed raster sends diameter as float16. Snap the intended
    # 38-unit board to unit scale despite that quantization.
    extent = (REFERENCE_DIAMETER / diameter.clamp_min(1e-6)).clamp(max=1)
    extent = torch.where(extent >= 0.999, 1.0, extent)
    y = axis(height, states.device)[None, :] / extent[:, None]
    x = axis(width, states.device)[None, :] / extent[:, None]
    rows = ((y + 1) * (height / 2)).floor().clamp(0, height - 1).long()
    cols = ((x + 1) * (width / 2)).floor().clamp(0, width - 1).long()
    valid = ((y.abs() <= 1)[:, None, :, None] & (x.abs() <= 1)[:, None, None, :]).to(states.dtype)
    local = gather_axis(gather_axis(states[:, :6], rows, 2), cols, 3)
    return torch.cat((local * valid, valid), dim=1), extent, valid


def native_field(canvas, extent):
    """Map canvas logits back to the original board-relative action grid."""
    height, width = canvas.shape[-2:]
    for dimension, size in ((2, height), (3, width)):
        pixels = (axis(size, canvas.device)[None, :] * extent[:, None] + 1) * (size / 2) - 0.5
        pixels = pixels.clamp(0, size - 1)
        lower = pixels.floor()
        low = lower.long()
        high = (low + 1).clamp(max=size - 1)
        fraction = pixels - lower
        if dimension == 2:
            fraction = fraction[:, None, :, None]
        else:
            fraction = fraction[:, None, None, :]
        low_fields = gather_axis(canvas, low, dimension)
        high_fields = gather_axis(canvas, high, dimension)
        canvas = torch.lerp(low_fields, high_fields, fraction.to(canvas.dtype))
    return canvas


def masked_pool(features, valid):
    """Mean of `features` over the board, weighted by how much of each cell it covers.

    The weights are divided by their total before the multiply, never the sum
    by it afterwards: TensorRT runs the exported graph in fp16, where a raw sum
    over a feature map passes 65504 long before the mean does, and the
    overflow came out of the value head as NaN ("invalid inference value" in
    the generator). Same function either way, including the clamp.
    """
    weights = F.adaptive_avg_pool2d(valid.float(), features.shape[-2:])
    weights = weights / weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    return (features * weights.to(features.dtype)).sum(dim=(-2, -1))
