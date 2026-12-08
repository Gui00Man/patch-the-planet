# Patch the Planet — restoring missing seismic data with a 2.5D U-Net

Deep-learning reconstruction of missing blocks of 3D seismic data, built on the
[ThinkOnward **Patch the Planet**](https://huggingface.co/datasets/thinkonward/patch-the-planet)
dataset (synthetic post-stack seismic volumes, CC BY 4.0).

In each 300 × 300 × 1259 volume a contiguous block covering **25 % of the inlines or
crosslines is removed**, and the task is to reconstruct it. Quality is measured with
the challenge metric: mean SSIM over the missing slices on the 0–255 rescaled data.

![U-Net vs linear interpolation on a held-out volume](figures/unet25d_big_vs_baseline.png)

*Inline 150 of a held-out volume. From left: original, 25 % removed, linear
interpolation between the gap edges, 2.5D U-Net. The network recovers the dipping
reflectors and the fault that interpolation smears out.*

## Results

Mean SSIM on 10 volumes never used for training ([val_files.json](val_files.json)),
with a random 25 % gap per volume:

| Method | SSIM |
|---|---|
| Linear interpolation (baseline) | 0.287 |
| 2D U-Net, L1 loss, 12k steps | 0.571 |
| 2.5D U-Net (±2 sections), L1 + SSIM loss, 20k steps | 0.616 |
| **2.5D U-Net (±4 sections, base 48), L1 + SSIM loss, 80k steps** | **0.647** |

For context, the official challenge leaderboard (closed March 2024) ranged from
0.641 (5th) to 0.700 (1st). The numbers are **not directly comparable** — this is
my own validation split, not a submission to the hidden test set — but they put
the approach in the same range.

Training logs for every run are in [logs/](logs/).

## Method

**Turning a 3D gap into a 2D problem.** Removing a block of inlines shows up as a
vertical band in every crossline section (and vice versa). The model fills that
band one section at a time, so a 3D volume becomes 300 independent 2D
inpainting problems.

**2.5D context.** The network also receives the *K* neighbouring sections on each
side of the one being filled (they share the same gap). This gives it 3D context
about structural dip and faults at the cost of a few extra input channels instead
of 3D convolutions.

**Network.** A 4-level U-Net (Conv–BN–GELU blocks, `model.py`) with input
`(2K+1 masked sections + mask)` and a sigmoid output. Known samples are copied
through unchanged; only the gap is predicted.

**Training** (`train.py`):
- random sections from the 90 training volumes, random 75-trace gap, 256-sample time crops,
  horizontal and neighbour-order flips;
- loss on the gap only: `0.2 · L1 + 0.8 · (1 − SSIM)`, with a differentiable SSIM
  matching scikit-image's settings, so the network is rewarded for sharp reflectors
  rather than a blurred average;
- AdamW + one-cycle LR, mixed precision, batch 8.

**Inference** (`evaluate.py`): each section is processed in overlapping 256-sample
time windows (stride 128) whose predictions are averaged.

The best model (K = 4, base 48 channels, 80k steps) trained for about 7 h on a
laptop RTX 3060 (6 GB).

## Repository layout

| File | Purpose |
|---|---|
| `download_data.py` | Download N volumes from Hugging Face and store them as float16 `.npy` cubes |
| `ptp.py` | Challenge-style rescaling, gap generation, linear baseline and SSIM scoring |
| `baseline.py` | Score the linear-interpolation baseline |
| `model.py` | 2D / 2.5D U-Net |
| `train.py` | Training script |
| `evaluate.py` | Baseline vs U-Net on the validation volumes |
| `plot_compare.py`, `plot_example.py` | Figures |
| `inspect_volume.py` | Quick look at a raw parquet volume |
| `volume_stats.json` | Cached 2nd/98th percentiles per volume |

## Reproducing

Requires Python 3.12 and a CUDA GPU.

```bash
pip install -r requirements.txt   # install the CUDA build of PyTorch for your system first
python download_data.py 100       # ~230 MB per volume as float16, ~22 GB in total
python baseline.py
python train.py --steps 80000 --neigh 4 --base 48 --ssim 0.8 --out unet25d_big.pt
python evaluate.py unet25d_big.pt
python plot_compare.py 0 figures/unet25d_big_vs_baseline.png unet25d_big.pt
```

The validation set is the fixed list in `val_files.json`; it needs those volumes to be
among the downloaded ones (the download order is seeded).

## Data and license

Data: ThinkOnward, *Patch the Planet*, CC BY 4.0, doi:[10.57967/hf/2923](https://doi.org/10.57967/hf/2923).
The data is not included in this repository.

Code: MIT License, see [LICENSE](LICENSE).
