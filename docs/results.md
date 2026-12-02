# Results and figure gallery

[Project overview](../README.md) · [Method](method.md) · [Data and reproducibility](reproduction.md)

## Results reported in the 2024 thesis

The table transcribes the thesis's pixel accuracy and mean intersection over union for the paired held-out cubes. These are historical results. The repository smoke checks verified the workflow and checkpoint loading on small inputs.

| Model | Epochs | Reported pixel accuracy | Reported mean IoU |
| --- | ---: | ---: | ---: |
| Baseline U-Net | 2 | 0.8808 | 0.5844 |
| Dilated U-Net | 2 | 0.8273 | 0.5054 |
| Baseline U-Net | 5 | 0.8876 | 0.5961 |
| Dilated U-Net | 5 | 0.9151 | 0.6981 |
| Baseline U-Net | 10 | 0.8705 | 0.5914 |
| Dilated U-Net | 10 | **0.9236** | **0.7366** |

![Mean IoU reported at 2, 5, and 10 epochs for the baseline and dilated U-Nets](figures/reported-mean-iou.png)

The baseline's reported mean IoU changed little between five and ten epochs. The dilated model improved over the same period. The thesis also reports remaining errors around faults and steeply dipping boundaries, where reflector continuity is weaker.

## Training examples

The grayscale panels show amplitudes. Their adjacent reference masks show the facies classes used for supervision.

![Two grayscale seismic sections and their reference facies masks](figures/training-sections.png)

## Test volume 1

Each row compares the same section with the baseline and dilated model predictions after ten epochs. The panels retain the colors used in the thesis. Mask colors can vary between plots, so compare the geometry of the boundaries within each panel.

![Two sections from test volume 1 with both model predictions](figures/test1-comparison.png)

## Test volume 2

These narrower sections come from the second held-out cube. The right panel in each pair is the ten-epoch dilated model prediction.

![Two sections from test volume 2 with dilated U-Net predictions](figures/test2-predictions.png)

![Both U-Net variants at ten epochs on matched sections from test volume 2](figures/test2-model-comparison.png)

## How the predictions evolved

![Baseline and dilated predictions for test volume 1 section 99 at two, five, and ten epochs](figures/predictions-by-epoch.png)

The six predictions are from thesis figures 28, 30, 33, 35, 38, and 40. The panel colors are preserved from the thesis. Compare the position and continuity of boundaries across the images.

![Approximate training and validation curves digitized from thesis figure 42](figures/training-loss.png)

The loss data are approximate because they were digitized from the ten-epoch plot in figure 42. The original training logs were unavailable for this plot.

The amplitude, reference-mask, and ten-epoch examples were cropped and relabeled from thesis figures 16 and 38–41. The cover uses panels from figure 40. The architecture and mean-IoU plots were redrawn from the implementation and reported values. See [third-party notices](../THIRD_PARTY_NOTICES.md) for the data and attribution.
