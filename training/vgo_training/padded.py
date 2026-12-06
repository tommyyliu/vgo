"""The `masked` board representation: every board at one stone scale, on a fixed canvas.

A `radius` net sees every board stretched over the whole canvas, with the stone
diameter in plane 6, so a stone on 1/18 is twice as many pixels as on 1/38. A
`masked` net keeps the 1/38 stone size on every board: a smaller board sits in
the middle of the canvas with an empty margin round it, and stone shapes are
the same pixels whatever the board.

The margin must then be invisible. Every layer behaves as if the board were the
whole canvas: features are zeroed off the board after each convolution, so the
board's edge is the zero padding a radius net knows from the canvas edge; norms
and pools take statistics over board cells only; upsampling is normalised by
the mask, which reproduces an ordinary resize's clamping at the edge. On 1/38
there is no margin and a masked net computes exactly what a radius net with the
same weights does. On a board whose edges fall on cell boundaries at every
stride, it computes what the radius net does on the board cropped out alone.

The first version (`padded`, until this file was rewritten) zeroed only the
input. Bias and convolution filled the margin from the first layer on, and
GroupNorm statistics on 1/18 came mostly from the 78% of the canvas off the
board. strong-mixed converted to it agreed with itself exactly on 1/38 and lost
4-196 on 1/18.

Plane 6 keeps the stone diameter on the board, as a radius net saw it, and is 0
in the margin like every other plane. It no longer says how large a stone is in
pixels, which is fixed, but it is still the only statement of the board's size.
"""

import torch
from torch.nn import functional as F

REFERENCE_DIAMETER = 2 / 38


def axis(size, device):
    """Cell centres in [-1, 1] across a canvas axis of `size` cells."""
    return (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * (2 / size) - 1


def gather_axis(data, axis_indices, dimension):
    batch, channels, height, width = data.shape
    if dimension == 3:
        index = axis_indices[:, None, None, :].expand(batch, channels, height, -1)
    else:
        index = axis_indices[:, None, :, None].expand(batch, channels, -1, width)
    return data.gather(dimension, index)


class Board:
    """Which cells of a feature map are on the board, at any resolution.

    The board covers the centred square |x|, |y| <= `extent` of the canvas in
    [-1, 1] coordinates. A cell is on it when its centre is, at every
    resolution, which keeps the masks symmetric and nested.
    """

    def __init__(self, extent):
        self.extent = extent
        self._masks = {}

    def mask(self, features):
        """(N, 1, H, W) of 0 and 1 matching `features`' size and dtype."""
        height, width = features.shape[-2:]
        key = (height, width, features.dtype)
        if key not in self._masks:
            rows = axis(height, features.device)[None, :].abs() <= self.extent[:, None]
            cols = axis(width, features.device)[None, :].abs() <= self.extent[:, None]
            self._masks[key] = (rows[:, None, :, None] & cols[:, None, None, :]).to(features.dtype)
        return self._masks[key]

    def weights(self, features):
        """The mask divided by its board-cell count: a mean is a weighted sum.

        Dividing first keeps every partial sum within the features' own range.
        TensorRT runs the exported graph in fp16, where a raw sum over a map
        passes 65504 long before the mean does; that once came out of the value
        head as NaN ("invalid inference value" in the generator).
        """
        mask = self.mask(features)
        return mask / mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1)


def center_pad(states):
    """Put each board on the canvas at 1/38 stone scale, centred, margin zero.

    Returns the canvas and its `Board`.
    """
    height, width = states.shape[-2:]
    diameter = states[:, 6, 0, 0].float()
    # The packed raster sends the diameter as float16. Snap the intended
    # 38-unit board to unit scale despite that quantization.
    extent = (REFERENCE_DIAMETER / diameter.clamp_min(1e-6)).clamp(max=1)
    extent = torch.where(extent >= 0.999, 1.0, extent)
    y = axis(height, states.device)[None, :] / extent[:, None]
    x = axis(width, states.device)[None, :] / extent[:, None]
    rows = ((y + 1) * (height / 2)).floor().clamp(0, height - 1).long()
    cols = ((x + 1) * (width / 2)).floor().clamp(0, width - 1).long()
    board = Board(extent)
    local = gather_axis(gather_axis(states, rows, 2), cols, 3)
    return local * board.mask(local), board


def masked(features, board):
    """Zero what lies off the board; `board` None is the radius net, untouched."""
    return features if board is None else features * board.mask(features)


def normalized(resize, features, board):
    """A linear resize that reads board cells only.

    Each output is the resize of the board-only map divided by the resize of
    the mask, so off-board cells carry no weight. Where a radius net's resize
    clamps to the edge row, this gives that row's value exactly.
    """
    if board is None:
        return resize(features)
    mask = board.mask(features)
    return resize(features * mask) / resize(mask).clamp_min(1e-3)


def masked_pool(features, board):
    """Mean of `features` over board cells."""
    if board is None:
        return features.mean(dim=(-2, -1))
    return (features * board.weights(features)).sum(dim=(-2, -1))


def masked_group_norm(norm, features, board):
    """`norm` (an nn.GroupNorm) with statistics over board cells only.

    Computed in float32 when training under autocast, as nn.GroupNorm is. The
    deviations are divided by their largest magnitude before squaring, and
    the variance never formed, so nothing in the exported graph exceeds the
    features' own range in fp16; the result is exactly d / sqrt(var + eps)
    for any positive scale.
    """
    if board is None:
        return norm(features)
    dtype = features.dtype
    values = features.float()
    batch, channels, height, width = values.shape
    groups = norm.num_groups
    grouped = values.reshape(batch, groups, channels // groups, height, width)
    mask = board.mask(values)[:, :, None]
    weights = board.weights(values)[:, :, None]
    mean = (grouped * weights).sum(dim=(-2, -1), keepdim=True).mean(dim=2, keepdim=True)
    deviation = (grouped - mean) * mask
    scale = deviation.abs().amax(dim=(2, 3, 4), keepdim=True).clamp_min(1e-2)
    unit = deviation / scale
    second = (unit * unit * weights).sum(dim=(-2, -1), keepdim=True).mean(dim=2, keepdim=True)
    small = (norm.eps ** 0.5) / scale
    result = (unit / torch.sqrt(second + small * small)).reshape(batch, channels, height, width)
    if norm.affine:
        result = result * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]
    return result.to(dtype)


def masked_batch_norm(norm, features, board):
    """`norm` (an nn.BatchNorm2d) in training mode, over board cells only.

    Only the training-time normalized heads use these norms; inference reads
    the unnormalized twins. So batch statistics are always used and running
    statistics are left alone: nothing reads them.
    """
    if board is None:
        return norm(features)
    dtype = features.dtype
    values = features.float()
    mask = board.mask(values)
    count = mask.sum().clamp_min(1)
    mean = (values * mask).sum(dim=(0, 2, 3)) / count
    deviation = (values - mean[None, :, None, None]) * mask
    variance = (deviation * deviation).sum(dim=(0, 2, 3)) / count
    result = deviation / torch.sqrt(variance + norm.eps)[None, :, None, None]
    if norm.affine:
        result = result * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]
    return result.to(dtype)


def native_field(canvas, board):
    """Map a canvas field back to the board's own grid, the action grid.

    Samples are clamped to the board's cells: at the edge a radius net's resize
    repeats the edge cell, and blending with the margin instead pulled every
    edge logit toward zero.
    """
    height, width = canvas.shape[-2:]
    extent = board.extent
    mask = board.mask(canvas)
    for dimension, size in ((2, height), (3, width)):
        # Off-board cells on each side; the mask is centred, so half of those off it.
        across = mask[:, 0, :, width // 2] if dimension == 2 else mask[:, 0, height // 2, :]
        first = ((size - across.sum(dim=1)) / 2)[:, None]
        last = size - 1 - first
        pixels = (axis(size, canvas.device)[None, :] * extent[:, None] + 1) * (size / 2) - 0.5
        pixels = torch.minimum(torch.maximum(pixels, first), last)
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
