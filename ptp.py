"""Shared helpers for Patch the Planet: masking, baselines and scoring.

The masking follows the challenge starter code: the volume is clipped to its
2nd-98th percentile and rescaled to 0-255, then a contiguous block covering
`percentile`% of the inline or crossline axis is removed.
"""
from dataclasses import dataclass

import numpy as np
from skimage.metrics import structural_similarity


@dataclass
class Gap:
    axis: int   # 0 = inline, 1 = crossline
    start: int
    end: int    # exclusive


def rescale(cube: np.ndarray) -> np.ndarray:
    """Clip to the 2nd-98th percentile and scale to 0-255 (float32)."""
    cube = cube.astype(np.float32)
    lo, hi = np.percentile(cube, [2, 98])
    return (np.clip(cube, lo, hi) - lo) / (hi - lo) * 255.0


def make_gap(cube: np.ndarray, rng: np.random.Generator, percentile: int = 25,
             axis: int | None = None) -> Gap:
    """Pick a random gap like the starter code (block of `percentile`% of one axis)."""
    if axis is None:
        axis = int(rng.integers(0, 2))
    size = int(round(cube.shape[axis] * percentile / 100))
    start = int(rng.integers(0, cube.shape[axis] - size))
    return Gap(axis, start, start + size)


def take(cube: np.ndarray, gap: Gap) -> np.ndarray:
    """Return the gap region, always shaped (gap_len, other_axis, time)."""
    sl = cube[gap.start:gap.end] if gap.axis == 0 else cube[:, gap.start:gap.end]
    return sl if gap.axis == 0 else sl.transpose(1, 0, 2)


def linear_fill(cube: np.ndarray, gap: Gap) -> np.ndarray:
    """Baseline: linearly blend the last slice before and the first slice after the gap.

    At a volume edge the single available neighbour slice is repeated.
    """
    vol = cube if gap.axis == 0 else cube.transpose(1, 0, 2)
    n = vol.shape[0]
    before = vol[gap.start - 1] if gap.start > 0 else None
    after = vol[gap.end] if gap.end < n else None
    before = after if before is None else before
    after = before if after is None else after
    length = gap.end - gap.start
    w = (np.arange(1, length + 1) / (length + 1))[:, None, None].astype(np.float32)
    return (1 - w) * before[None] + w * after[None]


def score(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean SSIM over the gap slices (0-255 data range), dropping min and max like the challenge."""
    vals = sorted(
        structural_similarity(t, p, data_range=255.0)
        for p, t in zip(pred.astype(np.float32), target.astype(np.float32))
    )
    if len(vals) > 2:
        vals = vals[1:-1]
    return float(np.mean(vals))
