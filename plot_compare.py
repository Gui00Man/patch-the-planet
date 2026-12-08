"""Before/after picture on a validation volume: original, gap, baseline, U-Net.

Usage: python plot_compare.py [volume_index_in_validation] [out.png]
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import unet_fill
from model import load_model
from ptp import Gap, linear_fill, score, take
from train import STATS, VAL_FILES

k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = sys.argv[2] if len(sys.argv) > 2 else "figures/unet_vs_baseline.png"
f = VAL_FILES[k]
lo, hi = json.load(open(STATS))[os.path.basename(f)]
cube01 = (np.clip(np.load(f).astype(np.float32), lo, hi) - lo) / (hi - lo)
cube255 = cube01 * 255
gap = Gap(axis=1, start=113, end=188)
holed = cube01.copy()
holed[:, gap.start:gap.end] = 0

model = load_model(sys.argv[3] if len(sys.argv) > 3 else "unet.pt")
base = linear_fill(cube255, gap)                # (gap, inline, time)
unet = unet_fill(model, holed, gap)
target = take(cube255, gap)
s_b, s_u = score(base, target), score(unet, target)

inline = 150
full = cube255[inline].T
holed_img = full.copy()
holed_img[:, gap.start:gap.end] = np.nan
b_img, u_img = full.copy(), full.copy()
b_img[:, gap.start:gap.end] = base[:, inline].T
u_img[:, gap.start:gap.end] = unet[:, inline].T

fig, axes = plt.subplots(1, 4, figsize=(20, 6.5), sharey=True)
titles = ["Original", "25% missing", f"Linear interpolation (SSIM {s_b:.2f})",
          f"U-Net (SSIM {s_u:.2f})"]
for ax, img, title in zip(axes, [full, holed_img, b_img, u_img], titles):
    ax.imshow(img, cmap="gray", aspect="auto", vmin=0, vmax=255)
    ax.axvline(gap.start, color="tab:red", lw=0.8, ls="--")
    ax.axvline(gap.end, color="tab:red", lw=0.8, ls="--")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("crossline")
axes[0].set_ylabel("time sample")
fig.suptitle(f"Restoring missing seismic data - inline {inline}, held-out volume  |  "
             "data: ThinkOnward Patch the Planet (CC BY 4.0)", fontsize=12)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(f"saved {out}  baseline {s_b:.4f}  U-Net {s_u:.4f}")
