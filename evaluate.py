"""Evaluate a checkpoint on held-out F3 volumes using both section directions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data import CLASSES, DEFAULT_SPLITS, load_volume, read_split, section
from networks import build_model


def evaluate_volume(model, seismic, labels, entries):
    expected = {(direction, index) for direction, size in zip("ix", seismic.shape[:2]) for index in range(size)}
    if set(entries) != expected:
        raise ValueError("Evaluation requires all inline and crossline sections for each volume")
    probabilities = np.zeros((*seismic.shape, CLASSES), dtype=np.float32)
    for direction, index in entries:
        image = section(seismic, direction, index).astype(np.float32)
        height, width = image.shape
        resize = (16 * (width // 16 + 1), 16 * (height // 16 + 1))
        sample = cv2.resize(image, resize)[None, ..., None]
        scores = model(sample, training=False).numpy()[0]
        section(probabilities, direction, index)[:] += cv2.resize(scores, (width, height))

    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for index, true in enumerate(labels):
        predicted = np.argmax(probabilities[index], axis=-1)
        valid = (true >= 0) & (true < CLASSES)
        bins = CLASSES * true[valid].astype(np.int64) + predicted[valid]
        confusion += np.bincount(bins, minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    return confusion


def summarize(confusion):
    diagonal = np.diag(confusion)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - diagonal
    observed = union > 0
    if not np.any(observed):
        raise ValueError("No labeled voxels in the evaluation data")
    iou = np.divide(diagonal, union, out=np.zeros(CLASSES), where=observed)
    return {
        "accuracy": float(diagonal.sum() / confusion.sum()),
        "mean_iou": float(iou[observed].mean()),
        "class_iou": [float(value) if valid else None for value, valid in zip(iou, observed)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices=("baseline", "dilated"), default="dilated")
    parser.add_argument("--filters", type=int, default=16)
    parser.add_argument("--split", choices=("test1", "test2", "both"), default="both")
    args = parser.parse_args()
    if args.filters < 1:
        parser.error("filters must be positive")

    model = build_model(args.model, filters=args.filters)
    model.load_weights(str(args.weights))
    splits = ("test1", "test2") if args.split == "both" else (args.split,)
    combined = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    results = {}
    for split in splits:
        seismic, labels = load_volume(args.data_dir / "test_once", split)
        entries = read_split(args.splits_dir, split, seismic.shape)
        confusion = evaluate_volume(model, seismic, labels, entries)
        combined += confusion
        results[split] = summarize(confusion)
    if len(splits) > 1:
        results["combined"] = summarize(combined)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
