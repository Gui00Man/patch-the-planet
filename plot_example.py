"""Save a picture of one volume: full section, section with the gap, baseline fill.

Usage: python plot_example.py volumes/<file>.npy out.png
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from ptp import Gap, linear_fill, rescale

cube = rescale(np.load(sys.argv[1]))
gap = Gap(axis=1, start=113, end=188)          # 25% of the crossline axis
inline = 150                                    # section shown (cuts across the gap)

full = cube[inline].T                           # (time, crossline)
holed = full.copy()
holed[:, gap.start:gap.end] = np.nan
filled = full.copy()
filled[:, gap.start:gap.end] = linear_fill(cube, gap)[:, inline].T

fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
for ax, img, title in zip(axes, [full, holed, filled],
                          ["Original", "25% missing", "Baseline: linear interpolation"]):
    ax.imshow(img, cmap="gray", aspect="auto", vmin=0, vmax=255)
    ax.set_title(title)
    ax.set_xlabel("crossline")
axes[0].set_ylabel("time sample")
fig.suptitle(f"Inline {inline}  -  data: ThinkOnward Patch the Planet (CC BY 4.0)")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=110)
print("saved", sys.argv[2])
