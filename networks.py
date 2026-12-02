"""The baseline and dilated U-Net models from the 2024 project."""

import tensorflow as tf
from tensorflow.keras import Model, layers


def convolution_block(inputs, filters):
    x = inputs
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(x)
        x = layers.Activation("relu")(x)
    return x


def build_model(variant, filters=16, classes=6, levels=4):
    inputs = layers.Input(shape=(None, None, 1))
    x = inputs
    skips = []
    for level in range(levels):
        x = convolution_block(x, filters * 2**level)
        skips.append(x)
        x = layers.MaxPool2D(2)(x)

    width = filters * 2**levels
    if variant == "baseline":
        x = convolution_block(x, width)
    elif variant == "dilated":
        branches = [
            layers.Conv2D(width, 3, activation="relu", padding="same", dilation_rate=rate)(x)
            for rate in (1, 2, 4, 8, 16, 32)
        ]
        x = layers.Add()(branches)
    else:
        raise ValueError(f"Unknown model variant: {variant}")

    for level in reversed(range(levels)):
        width = filters * 2**level
        x = layers.Conv2DTranspose(width, 3, strides=2, padding="same")(x)
        x = convolution_block(layers.Concatenate()([x, skips[level]]), width)
    outputs = layers.Conv2D(classes, 1, activation="softmax")(x)
    return Model(inputs, outputs, name="Model1" if variant == "baseline" else "Model2")


@tf.keras.utils.register_keras_serializable(package="SeismicSegmentation")
def mean_iou(y_true, y_pred):
    true = tf.argmax(y_true, axis=-1, output_type=tf.int32)
    predicted = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    hist = tf.math.confusion_matrix(
        tf.reshape(true, [-1]), tf.reshape(predicted, [-1]),
        num_classes=tf.shape(y_pred)[-1], dtype=tf.float32,
    )
    diagonal = tf.linalg.diag_part(hist)
    unions = tf.reduce_sum(hist, axis=0) + tf.reduce_sum(hist, axis=1) - diagonal
    return tf.reduce_mean(tf.boolean_mask(tf.math.divide_no_nan(diagonal, unions), unions > 0))
