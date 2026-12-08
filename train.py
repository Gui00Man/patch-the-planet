"""Train the gap-inpainting U-Net on sections cut across the gap.

A gap removing a block of inlines shows up as a vertical band in every crossline
section (and vice versa). We train on random sections with a random 75-trace band
removed, cropped to 256 time samples, and learn to fill the band.

2.5D: with --neigh K the network also sees the K sections on each side of the
one being filled (they have the same gap), which gives it 3D context.

Loss: L1 on the gap, optionally mixed with (1 - SSIM) on the gap so that the
network is rewarded for sharp, well-structured reflectors instead of a blur.

Volumes are split by file: the 10 volumes listed in val_files.json are never
used for training (fixed list, so adding more volumes keeps the comparison fair).

Usage:
  python train.py --steps 12000                          # 2D, L1   -> unet.pt
  python train.py --steps 16000 --neigh 2 --ssim 0.8 --out unet25d.pt
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from model import UNet

FULL_SIZE = 300 * 300 * 1259 * 2   # bytes of a complete float16 cube (skip files still downloading)
FILES = sorted(f.replace("\\", "/") for f in glob.glob("volumes/*.npy")
               if os.path.getsize(f) >= FULL_SIZE)
VAL_FILES = json.load(open("val_files.json"))
TRAIN_FILES = [f for f in FILES if f not in VAL_FILES]
GAP = 75            # 25% of 300 traces
WIDTH = 304         # 300 traces padded to a multiple of 16
T_CROP = 256
STATS = "volume_stats.json"


def volume_stats(files):
    """2nd/98th percentile of every volume (the challenge's 0-255 rescaling)."""
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    for f in files:
        key = os.path.basename(f)
        if key not in stats:
            lo, hi = np.percentile(np.load(f).astype(np.float32), [2, 98])
            stats[key] = [float(lo), float(hi)]
            json.dump(stats, open(STATS, "w"))
    return stats


def to_unit(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip(x.astype(np.float32), lo, hi) - lo) / (hi - lo)


def neighbours(idx: int, k: int, n: int = 300) -> np.ndarray:
    """Indices idx-k..idx+k, clipped at the volume edges."""
    return np.clip(np.arange(idx - k, idx + k + 1), 0, n - 1)


class Sections(IterableDataset):
    def __init__(self, files, stats, neigh=0, seed=0):
        self.files, self.stats, self.neigh, self.seed = files, stats, neigh, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) + int(time.time()))
        cubes = [np.load(f, mmap_mode="r") for f in self.files]
        while True:
            k = rng.integers(len(cubes))
            cube = cubes[k]
            lo, hi = self.stats[os.path.basename(self.files[k])]
            idx = neighbours(rng.integers(300), self.neigh)
            t0 = rng.integers(0, cube.shape[2] - T_CROP + 1)
            if rng.random() < 0.5:     # inline sections, gap along crossline
                secs = np.asarray(cube[idx[0]:idx[-1] + 1, :, t0:t0 + T_CROP])
                secs = secs[idx - idx[0]]
            else:                      # crossline sections, gap along inline
                secs = np.asarray(cube[:, idx[0]:idx[-1] + 1, t0:t0 + T_CROP])
                secs = secs[:, idx - idx[0]].transpose(1, 0, 2)
            secs = to_unit(secs, lo, hi).transpose(0, 2, 1)        # (2K+1, T, 300)
            if rng.random() < 0.5:
                secs = secs[:, :, ::-1]
            if rng.random() < 0.5:
                secs = secs[::-1]                                   # flip neighbour order
            stack = np.zeros((secs.shape[0], T_CROP, WIDTH), np.float32)
            stack[:, :, :300] = secs
            mask = np.zeros((1, T_CROP, WIDTH), np.float32)
            g0 = rng.integers(0, 300 - GAP + 1)
            mask[:, :, g0:g0 + GAP] = 1
            inp = np.concatenate([stack * (1 - mask), mask])
            target = stack[self.neigh:self.neigh + 1]
            yield torch.from_numpy(inp), torch.from_numpy(target), torch.from_numpy(mask)


def ssim_map(x: torch.Tensor, y: torch.Tensor, win: int = 7) -> torch.Tensor:
    """SSIM map with a 7x7 uniform window, data range 1 (same settings as scikit-image)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = win // 2
    mu = lambda t: F.avg_pool2d(F.pad(t, [pad] * 4, mode="reflect"), win, stride=1)
    mx, my = mu(x), mu(y)
    cov_norm = win * win / (win * win - 1)
    vx = cov_norm * (mu(x * x) - mx * mx)
    vy = cov_norm * (mu(y * y) - my * my)
    vxy = cov_norm * (mu(x * y) - mx * my)
    return ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))


def gap_loss(pred, target, mask, w_ssim):
    l1 = (torch.abs(pred - target) * mask).sum() / mask.sum()
    if w_ssim == 0:
        return l1, l1, torch.zeros(())
    s = (ssim_map(pred, target) * mask).sum() / mask.sum()
    return (1 - w_ssim) * l1 + w_ssim * (1 - s), l1, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--neigh", type=int, default=0, help="sections on each side (2.5D)")
    ap.add_argument("--ssim", type=float, default=0.0, help="weight of (1 - SSIM) in the loss")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--out", default="unet.pt")
    args = ap.parse_args()

    stats = volume_stats(FILES)
    loader = DataLoader(Sections(TRAIN_FILES, stats, args.neigh), batch_size=8,
                        num_workers=4, persistent_workers=True)
    dev = "cuda"
    model = UNet(base=args.base, neigh=args.neigh).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.steps)
    scaler = torch.amp.GradScaler()
    cfg = {"neigh": args.neigh, "base": args.base, "ssim": args.ssim, "steps": args.steps}
    print("config", cfg, flush=True)
    t_start = time.time()
    run = None
    for step, (x, y, m) in enumerate(loader, 1):
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x)
        loss, l1, s = gap_loss(pred.float(), y, m, args.ssim)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        cur = np.array([loss.item(), l1.item(), float(s)])
        run = cur if run is None else 0.98 * run + 0.02 * cur
        if step % 100 == 0:
            el = time.time() - t_start
            print(f"step {step}/{args.steps}  loss {run[0]:.4f}  L1 {run[1]:.4f}  SSIM(gap) {run[2]:.3f}  "
                  f"{el / 60:.1f} min, eta {el / step * (args.steps - step) / 60:.1f} min", flush=True)
        if step % 1000 == 0 or step == args.steps:
            torch.save({"config": cfg, "state": model.state_dict()}, args.out)
        if step >= args.steps:
            break
    print(f"done, saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
