"""Read benchmark volumes and prepare aligned seismic sections and masks."""

from pathlib import Path

import cv2
import numpy as np


CLASSES = 6
DEFAULT_SPLITS = Path(__file__).resolve().parent / "splits"
TARGET_HEIGHT = {"i": 688, "x": 400}


def load_volume(directory, stem):
    seismic = np.load(directory / f"{stem}_seismic.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(directory / f"{stem}_labels.npy", mmap_mode="r", allow_pickle=False)
    if seismic.ndim != 3 or seismic.shape != labels.shape or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{stem} must contain matching 3D amplitudes and integer labels")
    return seismic, labels


def read_split(directory, name, shape):
    path = directory / f"section_{name}.txt"
    entries = []
    for line in path.read_text(encoding="utf-8").split():
        direction, text = line.split("_", 1)
        index = int(text)
        if direction not in TARGET_HEIGHT or not 0 <= index < shape["ix".index(direction)]:
            raise ValueError(f"Invalid section index {line!r} in {path.name}")
        entries.append((direction, index))
    if not entries or len(entries) != len(set(entries)):
        raise ValueError(f"Empty or duplicate entries in {path.name}")
    return entries


def section(volume, direction, index):
    return volume[index, :, :] if direction == "i" else volume[:, index, :]


def section_batch(seismic, labels, direction, indices):
    height = TARGET_HEIGHT[direction]
    identity = np.eye(CLASSES, dtype=np.float32)
    images, masks = [], []
    for index in indices:
        image = cv2.resize(section(seismic, direction, index).astype(np.float32), (256, height))
        mask = section(labels, direction, index)
        if np.any((mask < 0) | (mask >= CLASSES)):
            raise ValueError("Training masks must use class IDs 0 through 5")
        mask = cv2.resize(mask.astype(np.uint8), (256, height), interpolation=cv2.INTER_NEAREST)
        images.append(image[..., None])
        masks.append(identity[mask])
    return np.stack(images), np.stack(masks)
