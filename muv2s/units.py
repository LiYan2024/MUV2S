"""mHuBERT-147 layer-9 features, train-only online k-means and unit assignment."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

DIM = 768
BLOCK = 8192
SEED = 152


def read_manifest(path):
    rows = []
    seen = set()
    splits = {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            key = row["id"]
            if not key or key in (".", "..") or "/" in key or "\\" in key or key in seen:
                raise ValueError(f"Duplicate or unsafe clip ID: {key}")
            seen.add(key)
            split, group = row["split"], row["source_video_id"]
            if split not in ("train", "val", "test") or not group or row["frames"] < 1:
                raise ValueError(f"Invalid manifest entry: {key}")
            if splits.setdefault(group, split) != split:
                raise ValueError(f"Source video spans splits: {group}")
            rows.append(row)
    if "train" not in splits.values():
        raise ValueError("No training split")
    return rows


def extract(rows, root, teacher, cache, device):
    import soundfile as sf
    from transformers import HubertModel, Wav2Vec2FeatureExtractor

    model = HubertModel.from_pretrained(teacher, local_files_only=True).to(device).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(teacher, local_files_only=True)
    cache.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            wav, sr = sf.read(root / row["audio"], dtype="float32")
            if sr != 16000 or wav.shape != (640 * row["frames"],):
                raise ValueError(f"Expected 16 kHz mono, 640 samples/frame: {row['id']}")
            captured = []
            hook = model.encoder.layers[8].register_forward_hook(
                lambda module, inputs, output, buffer=captured: buffer.append(output[0])
            )
            try:
                model(processor(wav, sampling_rate=sr, return_tensors="pt").input_values.to(device))
                x = captured[0][0].float().cpu().numpy().astype(np.float16)
            finally:
                hook.remove()
            check_shape(x, row)
            np.save(cache / (row["id"] + ".npy"), x, allow_pickle=False)


def check_shape(x, row):
    if x.shape != (2 * row["frames"] - 1, DIM) or not np.isfinite(x).all():
        raise ValueError(f"Invalid layer-9 features for {row['id']}")


def features(row, cache):
    x = np.load(cache / (row["id"] + ".npy"), allow_pickle=False).astype(np.float32)
    check_shape(x, row)
    return x


def batches(train, cache, epoch, device):
    order = list(train)
    random.Random(SEED + epoch).shuffle(order)
    buf, count = [], 0
    for row in order:
        x = features(row, cache)
        buf.append(x)
        count += len(x)
        # The original job flushes the short tail too, not into the next block.
        if count >= BLOCK:
            x = np.concatenate(buf)
            for i in range(0, len(x), BLOCK):
                yield torch.from_numpy(x[i : i + BLOCK]).to(device)
            buf, count = [], 0
    if buf:
        yield torch.from_numpy(np.concatenate(buf)).to(device)


def nearest(x, centers):
    return (
        x.square().sum(1, keepdim=True) + centers.square().sum(1)[None] - 2 * x @ centers.T
    ).argmin(1)


def fit(rows, cache, device, k=5000, passes=10):
    from sklearn.cluster import kmeans_plusplus

    train = [r for r in rows if r["split"] == "train"]
    if not train or k < 1 or passes < 1:
        raise ValueError("Need training examples, centers and passes")
    initial = next(batches(train, cache, 0, "cpu")).numpy()
    if len(initial) < k:
        raise ValueError("First training block has fewer feature vectors than clusters")
    initial, _ = kmeans_plusplus(initial, n_clusters=k, random_state=SEED, n_local_trials=2)
    c = torch.from_numpy(initial).to(device)
    counts = torch.zeros(k, device=device, dtype=torch.float64)
    for epoch in range(1, passes + 1):
        for x in batches(train, cache, epoch, device):
            ids = nearest(x, c)
            n = torch.bincount(ids, minlength=k).double()
            sums = torch.zeros_like(c).index_add_(0, ids, x)
            updated = counts + n
            active = n > 0
            c[active] = (
                (c[active].double() * counts[active, None] + sums[active].double())
                / updated[active, None]
            ).float()
            counts = updated
        print(f"Pass {epoch}/{passes}: {int(counts.sum())} cumulative frames", flush=True)
    return c


def assign(rows, cache, centers, output):
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        x = torch.from_numpy(features(row, cache))
        ids = torch.cat(
            [nearest(chunk.to(centers.device), centers).cpu() for chunk in x.split(BLOCK)]
        )
        np.save(output / (row["id"] + ".npy"), ids.numpy().astype(np.int32), allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--teacher", type=Path, help="Local mHuBERT-147 directory; omit for cached features"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--k", type=int, default=5000)
    parser.add_argument("--passes", type=int, default=10)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    cache = args.work / "features"
    args.work.mkdir(parents=True, exist_ok=True)
    if (args.work / "centroids.npy").exists() or (args.work / "units").exists():
        parser.error("Choose a fresh output directory for each codebook")
    if args.teacher:
        extract(rows, args.manifest.parent, args.teacher, cache, args.device)
    c = fit(rows, cache, args.device, args.k, args.passes)
    np.save(args.work / "centroids.npy", c.cpu().numpy(), allow_pickle=False)
    assign(rows, cache, c, args.work / "units")
    report = {
        "k": args.k,
        "passes": args.passes,
        "seed": SEED,
        "fit_split": "train",
        "layer": 9,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    }
    (args.work / "recipe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
