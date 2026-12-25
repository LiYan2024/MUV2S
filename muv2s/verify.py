"""Check released analysis codebooks, their metadata and their training histograms."""

import hashlib
import json
from pathlib import Path


def check(root):
    import numpy as np

    rows = json.loads((root / "codebooks/manifest.json").read_text())
    if [r["k"] for r in rows] != [4000, 5000, 6000]:
        raise ValueError("Unexpected codebook inventory")
    for row in rows:
        k = row["k"]
        path = root / f"codebooks/k{k}.npy"
        hist = root / f"evidence/histograms/k{k}.csv"
        for file, key in [(path, "sha256"), (hist, "histogram_sha256")]:
            if hashlib.sha256(file.read_bytes()).hexdigest() != row[key]:
                raise ValueError(f"Digest mismatch: {file}")
        x = np.load(path, allow_pickle=False)
        if x.dtype != np.dtype("<f4") or x.shape != (k, 768) or not np.isfinite(x).all():
            raise ValueError(f"Unexpected centroid tensor: {path}")
        print(f"K={k}: {x.shape}, float32; centroid and histogram SHA-256 OK")


if __name__ == "__main__":
    check(Path.cwd())
