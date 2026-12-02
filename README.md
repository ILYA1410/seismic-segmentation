![Seismic Segmentation — seismic amplitudes beside a predicted facies mask](docs/figures/cover.png)

**Seismic Segmentation** is a 2024 research project by **Ilia Akhmetshin**. It compares two U-Net variants that turn seismic reflection images into maps of six facies classes. The question was whether wider spatial context at the bottleneck would help the model follow geological boundaries in the Netherlands F3 survey.

> **[Method and model design →](docs/method.md)** · **[Data and reproduction →](docs/reproduction.md)** · **[Full results and thesis figure gallery →](docs/results.md)**

| Six facies classes | Two held-out volumes | Best reported mean IoU |
| :--- | :--- | :--- |
| One label per voxel after combining both viewing directions | Test volumes 1 and 2 from the Netherlands F3 benchmark | **0.7366** for the dilated U-Net after ten epochs |

## Study area and seismic data

The Netherlands F3 block lies offshore in the southern North Sea. The original survey was acquired in 1987 on a 25 × 25 m bin grid. The source survey has a 4 ms vertical sample interval in two-way travel time. The experiment used the separately released six-class benchmark, where the amplitudes and interpreted labels are already arranged into training and held-out NumPy volumes.

![Regional North Sea map and closer view with the Netherlands F3 survey center marked](docs/figures/f3-study-area.png)

*The marker is the published survey center, not the survey boundary. Location and acquisition details are from [TerraNubis / dGB Earth Sciences](https://terranubis.com/datainfo/F3-Demo-2023). Coastline data are from [Natural Earth](https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/).*

| Benchmark volume | Shape (inline × crossline × sample) | Role in the experiment |
| --- | ---: | --- |
| Training cube | 401 × 701 × 255 | 770 sections for training and 330 for validation |
| Test volume 1 | 200 × 701 × 255 | 901 sections evaluated in both directions |
| Test volume 2 | 601 × 200 × 255 | 801 sections evaluated in both directions |

> **[Data and reproduction →](docs/reproduction.md)** has the benchmark download, exact file layout, and commands for training and evaluation.

## From reflection amplitudes to facies masks

A seismic section shows how reflection amplitudes vary from trace to trace. The model sees those amplitudes as a single-channel image. Its training target is a reference facies mask. Adjacent zones in a mask can have different labels even where their reflection textures look similar.

![Two reference examples from the thesis with grayscale amplitudes on the left and interpreted facies masks on the right](docs/figures/training-sections.png)

*Examples from thesis figure 16. The panels retain their original colors.*

The workflow has four steps.

1. **Read orthogonal sections.** Slice the amplitude and label cubes at fixed inline or crossline indices. The versioned split files specify which sections belong to training, validation, and the two test volumes.
2. **Prepare paired inputs.** Resize the two section directions to 688 × 256 and 400 × 256 pixels for training. The published loader applies the same crop to the image and its mask and uses nearest-neighbor interpolation for class labels.
3. **Train a 2D U-Net.** The encoder builds spatial features, skip connections carry boundary detail to the decoder, and a softmax predicts six class probabilities per pixel.
4. **Combine both directions.** Resize the inline and crossline predictions back to the original grid, add the two scores at each voxel, and select the class with the highest combined score.

![Diagram of a seismic cube intersected by one inline and one crossline section](docs/figures/section-directions.png)

## Two U-Nets, one controlled comparison

Both networks use four encoder and four decoder stages with the same input and output format. Their bottlenecks give them different ways to gather context around a pixel.

| Model | Bottleneck | Parameters |
| --- | --- | ---: |
| Baseline U-Net | Two standard convolutions | 2,158,502 |
| Dilated U-Net | Six parallel convolution branches with dilation rates 1, 2, 4, 8, 16, and 32 | 3,044,262 |

![Architecture diagram showing the encoder, alternate bottlenecks, skip connections, decoder, and output](docs/figures/architecture.png)

The dilated branches look at a wider neighborhood without another pooling stage. The original study compared the models after 2, 5, and 10 epochs. It used categorical cross-entropy for training and intersection over union (IoU) to measure agreement between predicted and reference regions. Mean IoU averages the per-class overlaps.

> **[Method and model design →](docs/method.md)** explains the layer layout, augmentation, and how predictions are scored.

## What the experiment found

The baseline had the higher reported mean IoU at two epochs. The dilated model led at five and ten epochs. After ten epochs, it scored **0.7366 mean IoU** against **0.5914** for the baseline, a gap of **14.52 percentage points**. The thesis also reported **92.36% pixel accuracy** for that dilated checkpoint.

| Epochs | Baseline mean IoU | Dilated mean IoU | Baseline pixel accuracy | Dilated pixel accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 2 | **0.5844** | 0.5054 | **88.08%** | 82.73% |
| 5 | 0.5961 | **0.6981** | 88.76% | **91.51%** |
| 10 | 0.5914 | **0.7366** | 87.05% | **92.36%** |

| Mean IoU across checkpoints | Training and validation loss |
| --- | --- |
| ![Historical mean IoU for both U-Nets at 2, 5, and 10 epochs](docs/figures/reported-mean-iou.png) | ![Ten-epoch training and validation loss traced from the thesis plot](docs/figures/training-loss.png) |

*The table and mean-IoU chart report the historical thesis measurements. The loss curves were digitized from thesis figure 42, so the plotted values are approximate.*

### Same section at three checkpoints

The grid below follows section 99 from test volume 1 through both models and all three checkpoints. The upper boundaries stay relatively continuous. The deepest part of the section shows the largest differences in how the models group the facies regions.

![Six original predicted facies masks for section 99, comparing baseline and dilated models at 2, 5, and 10 epochs](docs/figures/predictions-by-epoch.png)

### What the two test volumes look like

The first volume includes tilted, folded, and disrupted reflectors. Even the stronger checkpoint shows localized gaps and irregular boundaries around some of those features. The narrower sections in the second volume make it easier to see whether the models keep a boundary continuous across the image.

![Original seismic sections from test volume 1 beside their baseline and dilated predictions](docs/figures/test1-comparison.png)

![Second test volume with two seismic sections and matched baseline and dilated predictions](docs/figures/test2-model-comparison.png)

*Each row or group shows matched sections. The original plotting palettes are preserved, so color alone should not be used to match classes across panels.*

> **[Full results and thesis figure gallery →](docs/results.md)** gives the original figure references, more test images, and the limitations of the comparison.

## Inspect the implementation

| File or folder | What it contains |
| --- | --- |
| [`networks.py`](networks.py) | Both U-Net definitions and the training IoU metric |
| [`data.py`](data.py) | Volume loading, split validation, and section preparation |
| [`train.py`](train.py) and [`evaluate.py`](evaluate.py) | Command-line training and scoring |
| [`splits/`](splits/) | Original section indices for training, validation, and tests |
| [`weights/`](weights/) | One original ten-epoch checkpoint for the dilated model |

The published commands were smoke-tested on small inputs. The archived weights also produced six-class probabilities on an actual F3 test section. Reproducing the full historical scores requires the original benchmark volumes, linked on the **[reproduction page](docs/reproduction.md)**.

## Viewing terms

Copyright © 2024 Ilia Akhmetshin. All rights reserved. See [LICENSE](LICENSE) for the original materials and [third-party notices](THIRD_PARTY_NOTICES.md) for benchmark imagery and map sources.
