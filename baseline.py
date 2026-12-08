"""Score the linear-interpolation baseline on the downloaded volumes.

Usage: python baseline.py [max_volumes]
"""
import glob
import sys

import numpy as np

from ptp import linear_fill, make_gap, rescale, score, take

files = sorted(glob.glob("volumes/*.npy"))
if len(sys.argv) > 1:
    files = files[: int(sys.argv[1])]
rng = np.random.default_rng(0)
scores = []
for f in files:
    cube = rescale(np.load(f))
    gap = make_gap(cube, rng)
    s = score(linear_fill(cube, gap), take(cube, gap))
    scores.append(s)
    print(f"{f.split(chr(92))[-1][:40]:40s} axis={gap.axis} gap={gap.start}-{gap.end} SSIM={s:.4f}")
print(f"\nvolumes: {len(scores)}  mean SSIM: {np.mean(scores):.4f}")
