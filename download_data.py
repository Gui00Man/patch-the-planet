"""Download N Patch the Planet volumes from Hugging Face and store them as compact .npy files.

Each parquet file holds one trace per row (columns Row, Col, then 1259 time samples).
We rebuild the cube as (inline=300, crossline=300, time=1259), save it as float16
(about 230 MB instead of 1.1 GB) and delete the parquet.

Data: ThinkOnward, "Patch the Planet", CC BY 4.0 (doi:10.57967/hf/2923).

Usage: python download_data.py [N]
"""
import os
import random
import sys

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "thinkonward/patch-the-planet"
OUT_DIR = "volumes"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SEED = 42


def parquet_to_cube(path: str) -> np.ndarray:
    """Rebuild a (300, 300, 1259) cube from a trace-per-row parquet file."""
    df = pd.read_parquet(path).sort_values(["Row", "Col"])
    rows, cols = df["Row"].nunique(), df["Col"].nunique()
    traces = df.drop(columns=["Row", "Col"]).to_numpy(dtype=np.float32)
    return traces.reshape(rows, cols, traces.shape[1])


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(
        f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
        if f.endswith(".parquet")
    )
    random.Random(SEED).shuffle(files)
    chosen = files[:N]
    print(f"{len(files)} volumes available, downloading {len(chosen)}", flush=True)

    for i, name in enumerate(chosen, 1):
        vol_id = os.path.basename(name).replace(".parquet", "")
        out = os.path.join(OUT_DIR, vol_id + ".npy")
        if os.path.exists(out):
            print(f"[{i}/{len(chosen)}] {vol_id} already there", flush=True)
            continue
        local = hf_hub_download(REPO, name, repo_type="dataset", local_dir=".")
        cube = parquet_to_cube(local)
        np.save(out, cube.astype(np.float16))
        os.remove(local)
        print(f"[{i}/{len(chosen)}] {vol_id} {cube.shape} saved", flush=True)


if __name__ == "__main__":
    main()
