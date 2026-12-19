"""Load the local labeled images once and fix independent train/dev/test splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import pickle
import struct
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from data import CLASS_NAMES, LabeledImages


CACHE_VERSION = 1
SPLITS = ("train", "val", "test")


def stratified_indices(ids, targets, seed):
    """Reserve 5% per class each for validation and untouched final testing."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    partitions = {name: [] for name in SPLITS}
    for label in range(len(CLASS_NAMES)):
        indices = np.flatnonzero(targets == label)
        if len(indices) < 3:
            raise ValueError(f"Class {CLASS_NAMES[label]} needs at least three images to create three splits")
        # Sort by stable ID so merely reordering CSV rows does not change membership.
        indices = rng.permutation(indices[np.argsort(ids[indices])])
        holdout_size = max(1, round(0.05 * len(indices)))
        partitions["test"].extend(indices[:holdout_size])
        partitions["val"].extend(indices[holdout_size:2 * holdout_size])
        partitions["train"].extend(indices[2 * holdout_size:])
    return {
        name: torch.from_numpy(np.asarray(sorted(indices, key=ids.__getitem__), dtype=np.int64))
        for name, indices in partitions.items()
    }


def source_signature(dataset):
    """Invalidate the cache if the sample mapping or source file metadata changes."""
    digest = hashlib.sha256(dataset.samples_sha256.encode("ascii"))
    for path, _ in dataset.samples:
        info = path.stat()
        digest.update(struct.pack("<Qqq", info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return digest.hexdigest()


def decoded_pixels(dataset, workers):
    """Read checked RGB pixels, rejecting exact duplicates before splitting."""
    pixels = np.empty((len(dataset), 32, 32, 3), dtype=np.uint8)
    first_seen = {}

    def decode(index):
        image, _ = dataset[index]
        raw = image.tobytes()
        return raw, hashlib.sha256(raw).digest()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (raw, key) in enumerate(pool.map(decode, range(len(dataset)))):
            image_id = dataset.ids[index]
            if key in first_seen:
                raise ValueError(f"Exact duplicate RGB images at IDs {first_seen[key]} and {image_id}; "
                                 "resolve duplicates before splitting")
            first_seen[key] = image_id
            pixels[index] = np.frombuffer(raw, dtype=np.uint8).reshape(32, 32, 3)
    return torch.from_numpy(pixels).permute(0, 3, 1, 2)


def load_pixels(dataset, image_dir, labels_csv, cache_path, workers):
    if cache_path is None:
        return decoded_pixels(dataset, workers)

    cache_path = Path(cache_path).resolve()
    if (cache_path.suffix.lower() != ".pt" or cache_path == Path(labels_csv).resolve()
            or Path(image_dir).resolve() in cache_path.parents):
        raise ValueError("Pixel cache must be a .pt file outside the input image directory and labels CSV")
    signature = source_signature(dataset)
    if cache_path.is_file():
        try:
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Cannot read pixel cache {cache_path}; choose a new --cache path") from exc
        if not isinstance(cache, dict) or set(cache) != {"version", "signature", "pixels"}:
            raise ValueError(f"Refusing to replace a non-cache file at {cache_path}; choose a new --cache path")
        if (cache["version"], cache["signature"]) == (CACHE_VERSION, signature):
            pixels = cache.get("pixels")
            if isinstance(pixels, torch.Tensor) and pixels.dtype == torch.uint8 and pixels.shape == (len(dataset), 3, 32, 32):
                return pixels

    pixels = decoded_pixels(dataset, workers)
    if source_signature(dataset) != signature:
        raise RuntimeError("Image files changed during cache creation; retry with stable inputs")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache_path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            torch.save({"version": CACHE_VERSION, "signature": signature, "pixels": pixels}, file)
        os.replace(temporary, cache_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return pixels


def load_data(image_dir="train_images", labels_csv="train_labels.csv", *, split_seed=42, cache_path=None, workers=8):
    """Return (train, val, test, manifest). Each split holds CPU NCHW uint8 images and int64 labels."""
    dataset = LabeledImages(image_dir, labels_csv, transform=None)
    targets = torch.tensor([label for _, label in dataset.samples], dtype=torch.int64)
    partitions = stratified_indices(dataset.ids, targets, split_seed)
    pixels = load_pixels(dataset, image_dir, labels_csv, cache_path, workers)
    manifest = {
        "split_seed": split_seed,
        "split_policy": "per-class 90% train / 5% validation / 5% final test, rounded per class",
        "labels_sha256": dataset.labels_sha256,
        "samples_sha256": dataset.samples_sha256,
        "pixels_sha256": hashlib.sha256(pixels.permute(0, 2, 3, 1).contiguous().numpy()).hexdigest(),
        "class_names": list(CLASS_NAMES),
    }
    splits = []
    for name, indices in partitions.items():
        labels = targets[indices]
        manifest[f"{name}_ids"] = [dataset.ids[index] for index in indices.tolist()]
        manifest[f"{name}_class_counts"] = labels.bincount(minlength=len(CLASS_NAMES)).tolist()
        splits.append((pixels[indices], labels))
    return (*splits, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="train_images")
    parser.add_argument("--labels", default="train_labels.csv")
    parser.add_argument("--cache", default="outputs/accuracy_pixels.pt")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    train, val, test, _ = load_data(args.images, args.labels, split_seed=args.split_seed, cache_path=args.cache)
    print(f"Prepared {len(train[1]):,} training, {len(val[1]):,} validation and {len(test[1]):,} final test images.")
