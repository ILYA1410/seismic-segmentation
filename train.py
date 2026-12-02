"""Train either U-Net variant on the six-class Netherlands F3 benchmark."""

import argparse
import json
import math
from pathlib import Path

import tensorflow as tf

from data import CLASSES, DEFAULT_SPLITS, load_volume, read_split, section_batch
from networks import build_model, mean_iou


def augment(images, masks):
    def crop_and_resize():
        shape = tf.shape(images)[1:3]
        crop = tf.cast(tf.round(tf.cast(shape, tf.float32) * 0.75), tf.int32)
        top = tf.random.uniform([], 0, shape[0] - crop[0] + 1, dtype=tf.int32)
        left = tf.random.uniform([], 0, shape[1] - crop[1] + 1, dtype=tf.int32)
        image_crop = images[:, top:top + crop[0], left:left + crop[1], :]
        mask_crop = masks[:, top:top + crop[0], left:left + crop[1], :]
        return tf.image.resize(image_crop, shape), tf.image.resize(mask_crop, shape, method="nearest")

    return tf.cond(tf.random.uniform([]) < 0.5, crop_and_resize, lambda: (images, masks))


def dataset(seismic, labels, entries, batch_size, training=False):
    groups = [[index for axis, index in entries if axis == direction] for direction in "ix"]

    def batches():
        for direction, indices in zip("ix", groups):
            for start in range(0, len(indices), batch_size):
                yield section_batch(seismic, labels, direction, indices[start:start + batch_size])

    specs = (
        tf.TensorSpec((None, None, 256, 1), tf.float32),
        tf.TensorSpec((None, None, 256, CLASSES), tf.float32),
    )
    steps = sum(math.ceil(len(indices) / batch_size) for indices in groups)
    samples = tf.data.Dataset.from_generator(batches, output_signature=specs)
    samples = samples.apply(tf.data.experimental.assert_cardinality(steps))
    if training:
        samples = samples.map(augment)
    return samples.prefetch(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("baseline", "dilated"), default="dilated")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--filters", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.filters, args.batch_size) < 1:
        parser.error("epochs, filters, and batch size must be positive")
    tf.keras.utils.set_random_seed(42)

    seismic, labels = load_volume(args.data_dir / "train", "train")
    training = read_split(args.splits_dir, "train", seismic.shape)
    validation = read_split(args.splits_dir, "val", seismic.shape)
    if set(training) & set(validation):
        raise ValueError("Training and validation split lists overlap")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, filters=args.filters)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy",
                  metrics=["accuracy", mean_iou])
    history = model.fit(
        dataset(seismic, labels, training, args.batch_size, training=True),
        validation_data=dataset(seismic, labels, validation, args.batch_size),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(args.output_dir / "best.weights.h5"),
                                                save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.EarlyStopping(patience=10),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=5e-7),
        ],
    )
    model.save_weights(str(args.output_dir / "last.weights.h5"))
    metrics = {name: [float(value) for value in values] for name, values in history.history.items()}
    (args.output_dir / "history.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
