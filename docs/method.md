# Method and model design

[Project overview](../README.md) · [Data and reproducibility](reproduction.md) · [Results](results.md)

## Task

A 2D seismic section records amplitude variations across traces and depth samples. The networks learn from paired amplitude sections and manually interpreted facies masks. They return six class probabilities at each pixel. The evaluation program combines predictions from both survey directions to produce a 3D facies label volume.

The input arrays are indexed as `[inline, crossline, sample]`. The training code resizes inline sections to 688 × 256 and crossline sections to 400 × 256, then adds a single input channel. Augmentation sometimes crops and rescales the amplitude and mask together. The publication code uses one shared crop and nearest-neighbor interpolation for categorical masks.

## Architecture

![Diagram showing the shared four-stage encoder and decoder with skip connections and a selectable bottleneck](figures/architecture.png)

Both networks use repeated 3 × 3 convolutions, ReLU, max pooling, and transposed-convolution upsampling. Skip connections carry encoder features into matching decoder stages. A 1 × 1 convolution and softmax produce the six output probabilities.

| Variant | Bottleneck | Trainable parameters |
| --- | --- | ---: |
| Baseline U-Net | Two standard convolutions | 2,158,502 |
| Dilated U-Net | Six parallel convolutions with dilation rates 1, 2, 4, 8, 16, and 32. Their outputs are added. | 3,044,262 |

These counts use the archived configuration with 16 starting filters. The dilated branches expand the receptive field without adding another downsampling stage. The models use Adam and categorical cross-entropy. The training program records accuracy and mean IoU during validation.

## Evaluation

Each held-out inline and crossline is resized to dimensions compatible with the four pooling stages. The section predictions are resized back to the original grid and added to the volume probabilities. The final label for each voxel is the class with the largest combined score.

The evaluation script reports per-volume and combined accuracy, mean IoU, and per-class IoU. It computes IoU from a confusion matrix rather than averaging scores from individual sections. Mean IoU averages only classes with a nonempty union.
