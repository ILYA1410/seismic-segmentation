# Data and reproducibility

[Project overview](../README.md) · [Method](method.md) · [Results](results.md)

## Benchmark data

The code expects the six-class **Facies Classification Benchmark** published by Yazeed Alaudah, Patrycja Michałowicz, Motaz Alfarraj, and Ghassan AlRegib. Use the `data.zip` linked from the benchmark record. The two held-out cubes are supplied by the dataset. The section lists for the project's training and validation split are versioned in `splits/`.

- [Dataset record and download](https://doi.org/10.5281/zenodo.3755060)
- [Benchmark publication](https://doi.org/10.1190/INT-2018-0249.1)
- [Upstream benchmark repository](https://github.com/yalaudah/facies_classification_benchmark)

After extracting the dataset, point `--data-dir` at the directory with this layout.

```text
data/
├── train/
│   ├── train_seismic.npy
│   └── train_labels.npy
└── test_once/
    ├── test1_seismic.npy
    ├── test1_labels.npy
    ├── test2_seismic.npy
    └── test2_labels.npy
```

Amplitudes and labels must have matching 3D shapes. The benchmark training cube has shape 401 × 701 × 255. Training labels are integers from 0 to 5. Split entries use `i_<index>` or `x_<index>` for zero-based inline and crossline indices. To supply a different split layout, pass `--splits-dir`. Sections from the same training cube can intersect between orthogonal directions. The two test cubes provide the held-out evaluation.

## Environment

The publication commands were checked with Python 3.10 and TensorFlow 2.13 on CPU. Install the pinned dependencies in a virtual environment if you have permission from the rights holder to run the code.

```bash
python -m pip install -r requirements.txt
```

## Run an evaluation

The included checkpoint was saved after ten epochs for the dilated model with 16 initial filters. Start with one volume if you want a shorter run. Full evaluation keeps one probability volume in memory and can take substantial time on CPU.

```bash
python evaluate.py --data-dir data --model dilated \
  --weights weights/dilated-unet-10ep.weights.h5 --split test1
```

Use `--split both` for separate results on the two cubes and a combined result. The command reports metrics as JSON.

## Train from scratch

```bash
python train.py --data-dir data --model baseline --epochs 10 --output-dir runs/baseline
python train.py --data-dir data --model dilated --epochs 10 --output-dir runs/dilated
```

Each run saves the best validation-loss checkpoint, the final checkpoint, and the training history. This publication adds configurable paths and consistent mask interpolation to the original experiments. For the historical numbers and example predictions, see [Results](results.md).
