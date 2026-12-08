"""Compare the baseline and the U-Net on the validation volumes (never seen in training).

For each volume a 25% gap is cut exactly like in the challenge, then filled by
(1) linear interpolation and (2) the U-Net, section by section across the gap.
The score is the challenge-style mean SSIM on the 0-255 scale.

Usage: python evaluate.py [weights.pt]
"""
import os
import sys

import numpy as np
import torch

from model import load_model
from ptp import linear_fill, make_gap, score, take
from train import STATS, T_CROP, VAL_FILES, WIDTH, neighbours

STRIDE = 128


@torch.no_grad()
def unet_fill(model, cube01: np.ndarray, gap) -> np.ndarray:
    """Fill the gap of a [0,1] cube; returns (gap_len, other_axis, time) on 0-255."""
    vol = cube01 if gap.axis == 0 else cube01.transpose(1, 0, 2)   # gap along axis 0
    n_other, n_t = vol.shape[1], vol.shape[2]
    out = np.zeros((gap.end - gap.start, n_other, n_t), np.float32)
    starts = list(range(0, n_t - T_CROP + 1, STRIDE))
    if starts[-1] != n_t - T_CROP:
        starts.append(n_t - T_CROP)
    weight = np.zeros(n_t, np.float32)
    for t0 in starts:
        weight[t0:t0 + T_CROP] += 1
    mask = np.zeros((T_CROP, WIDTH), np.float32)
    mask[:, gap.start:gap.end] = 1
    k = model.center
    for j in range(n_other):                       # section across the gap: (traces, time)
        secs = vol[:, neighbours(j, k, n_other), :]                # (300, 2K+1, time)
        acc = np.zeros((300, n_t), np.float32)
        batch = []
        for t0 in starts:
            img = np.zeros((2 * k + 1, T_CROP, WIDTH), np.float32)
            img[:, :, :300] = secs[:, :, t0:t0 + T_CROP].transpose(1, 2, 0)
            batch.append(np.concatenate([img * (1 - mask), mask[None]]))
        x = torch.from_numpy(np.stack(batch)).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x).float().cpu().numpy()[:, 0, :, :300]   # (n_win, T, 300)
        for t0, p in zip(starts, pred):
            acc[:, t0:t0 + T_CROP] += p.T
        acc /= weight
        out[:, j, :] = acc[gap.start:gap.end]
    return out * 255.0


def main():
    import json
    weights = sys.argv[1] if len(sys.argv) > 1 else "unet.pt"
    stats = json.load(open(STATS))
    model = load_model(weights)
    rng = np.random.default_rng(123)
    rows = []
    for f in VAL_FILES:
        lo, hi = stats[os.path.basename(f)]
        cube01 = (np.clip(np.load(f).astype(np.float32), lo, hi) - lo) / (hi - lo)
        cube255 = cube01 * 255.0
        gap = make_gap(cube255, rng)
        target = take(cube255, gap)
        s_base = score(linear_fill(cube255, gap), target)
        holed = cube01.copy()
        if gap.axis == 0:
            holed[gap.start:gap.end] = 0
        else:
            holed[:, gap.start:gap.end] = 0
        s_unet = score(unet_fill(model, holed, gap), target)
        rows.append((s_base, s_unet))
        print(f"{os.path.basename(f)[:40]:40s} axis={gap.axis}  baseline {s_base:.4f}  U-Net {s_unet:.4f}",
              flush=True)
    b, u = np.mean(rows, axis=0)
    print(f"\nvalidation volumes: {len(rows)}   baseline SSIM {b:.4f}   U-Net SSIM {u:.4f}")


if __name__ == "__main__":
    main()
