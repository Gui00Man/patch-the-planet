"""Load one Patch the Planet volume and print basic facts about it."""
import sys
import time

import numpy as np
import pandas as pd

path = sys.argv[1]
t0 = time.time()
df = pd.read_parquet(path)
print("columns:", list(df.columns[:5]), "... total", len(df.columns))
print("rows:", len(df), "load s:", round(time.time() - t0, 1))
arr = df.drop(columns=["Row", "Col"]).values.reshape((1259, 300, 300))
print("shape:", arr.shape, "dtype:", arr.dtype)
print("min/max/mean/std:", arr.min(), arr.max(), arr.mean(), arr.std())
print("p2/p98:", np.percentile(arr, 2), np.percentile(arr, 98))
