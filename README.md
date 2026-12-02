![Seismic Segmentation — seismic amplitudes beside a predicted facies mask](docs/figures/cover.png)

Seismic Segmentation is a 2024 research project by **Ilia Akhmetshin**. It compares two U-Net variants that assign one of six facies classes to each pixel in a seismic section from the Netherlands F3 survey.

[Method and model design](docs/method.md) · [Data and reproducibility](docs/reproduction.md) · [Results and figure gallery](docs/results.md)

## From seismic sections to facies masks

The two models share a four-stage encoder and decoder. The second model uses parallel dilated convolutions at the bottleneck to capture context at several scales. At evaluation time, the program combines predictions from inline and crossline sections before assigning a class to each voxel.

![Two seismic amplitude sections paired with their reference facies masks](docs/figures/training-sections.png)

## What the comparison found

The baseline U-Net led at two epochs. After ten epochs the dilated variant reached the highest mean IoU reported in the thesis, **0.7366**, compared with **0.5914** for the baseline. Faulted areas and steep boundaries remained difficult. The [results page](docs/results.md) shows the full comparison and examples from both held-out volumes.

![Test volume 1 seismic panels and facies predictions from the two U-Nets](docs/figures/test1-comparison.png)

## Repository contents

| File or folder | Role |
| --- | --- |
| [`networks.py`](networks.py) | Baseline and dilated U-Net definitions |
| [`data.py`](data.py) | Volume loading and aligned section preparation |
| [`train.py`](train.py) and [`evaluate.py`](evaluate.py) | Training and held-out evaluation commands |
| [`splits/`](splits/) | Section indices used in the project |
| [`weights/`](weights/) | One original weights checkpoint for the ten-epoch dilated model |
| [`docs/`](docs/) | English notes and figures adapted from the thesis |

The source volumes are distributed separately by the [F3 benchmark authors](docs/reproduction.md#benchmark-data). The full thesis, presentation, archives, and other checkpoints are outside this publication.

## Viewing terms

Copyright © 2024 Ilia Akhmetshin. All rights reserved. See [LICENSE](LICENSE) for the public viewing terms and [third-party notices](THIRD_PARTY_NOTICES.md) for the underlying benchmark data and imagery.
