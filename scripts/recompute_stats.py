"""
Recompute stats.json for a local LeRobot dataset from its parquet data.

LeRobot's built-in stats aggregation can produce incorrect quantile values
because quantiles can't be properly combined without raw data. This script
recomputes all non-image/video stats (state, action, timestamps, indices)
from the actual parquet files, including correct quantiles.

Image/video stats are preserved from the existing stats.json since their
mean/std are computed correctly by LeRobot.

Usage:
    python scripts/recompute_stats.py /path/to/dataset

Or imported:
    from scripts.recompute_stats import recompute_stats
    recompute_stats("/path/to/dataset")
"""

import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def recompute_stats(dataset_root: str | Path) -> None:
    dataset_root = Path(dataset_root)
    stats_path = dataset_root / "meta" / "stats.json"
    info_path = dataset_root / "meta" / "info.json"

    with open(info_path) as f:
        info = json.load(f)
    with open(stats_path) as f:
        old_stats = json.load(f)

    features = info["features"]

    # Find parquet files (support both episode_*.parquet and file-*.parquet)
    parquet_files = sorted(
        glob.glob(str(dataset_root / "data" / "chunk-*" / "episode_*.parquet"))
    )
    if not parquet_files:
        parquet_files = sorted(
            glob.glob(str(dataset_root / "data" / "chunk-*" / "file-*.parquet"))
        )
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {dataset_root / 'data'}")

    # Determine which columns to recompute (skip image/video)
    skip_dtypes = {"image", "video"}
    recompute_cols = [k for k, v in features.items() if v["dtype"] not in skip_dtypes]

    # Read data from all parquet files
    col_data: dict[str, list] = {col: [] for col in recompute_cols}
    for fpath in parquet_files:
        t = pq.read_table(fpath, columns=recompute_cols)
        for col in recompute_cols:
            col_data[col].extend(t.column(col).to_pylist())

    stats = {}
    for col in recompute_cols:
        shape = features[col]["shape"]
        is_vector = shape[0] > 1

        arr = np.array(col_data[col], dtype=np.float64)
        n = arr.shape[0]

        if is_vector:
            stats[col] = {
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "count": [n],
                "q01": np.quantile(arr, 0.01, axis=0).tolist(),
                "q10": np.quantile(arr, 0.10, axis=0).tolist(),
                "q50": np.quantile(arr, 0.50, axis=0).tolist(),
                "q90": np.quantile(arr, 0.90, axis=0).tolist(),
                "q99": np.quantile(arr, 0.99, axis=0).tolist(),
            }
        else:
            stats[col] = {
                "min": [float(arr.min())],
                "max": [float(arr.max())],
                "mean": [float(arr.mean())],
                "std": [float(arr.std())],
                "count": [n],
                "q01": [float(np.quantile(arr, 0.01))],
                "q10": [float(np.quantile(arr, 0.10))],
                "q50": [float(np.quantile(arr, 0.50))],
                "q90": [float(np.quantile(arr, 0.90))],
                "q99": [float(np.quantile(arr, 0.99))],
            }

    # Preserve image/video stats from existing stats.json (mean/std are correct)
    for key, feat in features.items():
        if feat["dtype"] in skip_dtypes and key in old_stats:
            stats[key] = old_stats[key]

    # Write with original key order
    ordered = {}
    for k in old_stats:
        if k in stats:
            ordered[k] = stats[k]
    for k in stats:
        if k not in ordered:
            ordered[k] = stats[k]

    with open(stats_path, "w") as f:
        json.dump(ordered, f, indent=4)

    print(
        f"Recomputed stats for {len(recompute_cols)} columns "
        f"from {len(parquet_files)} parquet files ({n} rows)"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} /path/to/dataset")
        sys.exit(1)
    recompute_stats(sys.argv[1])
