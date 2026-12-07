<div align="center">

# RetinaNet: Dense Object Detection with Focal Loss

**A PyTorch implementation of RetinaNet (ResNet-101 + FPN) on PASCAL VOC2007, comparing Binary Cross-Entropy and Focal Loss.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-PASCAL%20VOC2007-4C8BF5)
![Colab](https://img.shields.io/badge/Google-Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Losses](#bce-vs-focal-loss) · [Results](#results) · [Run](#running-the-notebook) · [Report](AI_RetinaNet_Final_Report.pdf)

</div>

---

## Overview

One-stage detectors such as [RetinaNet](https://arxiv.org/abs/1708.02002) (Lin et al., 2017) score tens of thousands of anchor boxes per image, and almost all of them are background.
With a plain cross-entropy loss, these easy negatives dominate the gradient.
**Focal Loss** down-weights well-classified examples so that training focuses on the hard ones.

This project builds the full detection pipeline and trains the same model twice, once with BCE and once with Focal Loss, to compare them:

| Part | Content |
|---|---|
| Data pipeline | Custom `VOCDataset`, ImageNet normalization, random horizontal flip with box mirroring, `collater` for variable-size images and annotations, aspect-ratio batch sampler |
| Model | ResNet-101 backbone, Feature Pyramid Network (P3 to P7), shared classification and box-regression subnets |
| Anchors | 9 anchors per location (3 scales × 3 aspect ratios) on 5 pyramid levels |
| Losses | Binary cross-entropy and Focal Loss for classification, smooth L1 for box regression |
| Inference | Score threshold 0.05 and per-class non-maximum suppression (IoU 0.5) |

*Assignment 1 of CSE4007 Artificial Intelligence, Hanyang University (Seoul), April 2026.*

## Architecture

```mermaid
flowchart LR
    I["Image"] --> R["ResNet-101"]
    R -- "C3, C4, C5" --> F["Feature Pyramid Network"]
    F --> L["P3 · P4 · P5 · P6 · P7<br>(256 channels each)"]
    L --> CS["Class subnet<br>4 × conv 3x3 → K·A outputs"]
    L --> BS["Box subnet<br>4 × conv 3x3 → 4·A outputs"]
    A["Anchors<br>A = 9 per location"] -.-> BS
    CS --> N["Score threshold + NMS"]
    BS --> N
    N --> D["Detections"]
```

- **FPN**: 1×1 lateral convolutions on C3, C4 and C5, a top-down pathway with nearest-neighbour upsampling, and 3×3 smoothing convolutions. P6 and P7 come from stride-2 convolutions on top of C5.
- **Subnets**: both heads are shared across all pyramid levels. The class subnet predicts $K \times A$ sigmoid scores ($K = 20$ VOC classes, $A = 9$ anchors); the box subnet predicts 4 offsets $(\delta x, \delta y, \delta w, \delta h)$ per anchor.
- **Prior initialization**: the bias of the last classification layer is set to $-\log\frac{1-\pi}{\pi}$ with $\pi = 0.01$, so every anchor starts as background with probability 0.99 and the loss does not explode at the first iterations.
- **Anchors**: scales $2^0, 2^{1/3}, 2^{2/3}$, aspect ratios 1:2, 1:1 and 2:1, base area $32^2 \cdot 4^{\,l-3}$ on level $P_l$.

## BCE vs Focal Loss

Anchors with IoU ≥ 0.5 with a ground-truth box are positives, anchors with IoU < 0.4 are negatives, and the others are ignored.

**Binary cross-entropy**, where $t \in \{0, 1\}$ is the target and $p$ the predicted probability:

$$\mathcal{L}_{\text{BCE}} = -\big(t \log p + (1-t)\log(1-p)\big)$$

**Focal Loss** adds a modulating factor that vanishes for easy examples:

$$\mathcal{L}_{\text{FL}} = -\alpha_t\,(1 - p_t)^{\gamma}\,\log(p_t), \qquad p_t = \begin{cases} p & \text{if } t = 1 \\ 1 - p & \text{otherwise} \end{cases}$$

with $\alpha = 0.25$ and $\gamma = 2$, as in the paper. With $\gamma = 0$ it reduces to a weighted BCE.

In both cases the total loss is the classification loss summed over all anchors plus the smooth L1 regression loss on positive anchors, both normalized by the number of positive anchors.

## Training

| Setting | Value |
|---|---|
| Backbone | ResNet-101, ImageNet pretrained, batch norm frozen |
| Optimizer | Adam, learning rate 1 × 10⁻⁵ |
| Scheduler | `ReduceLROnPlateau` (patience 3) |
| Gradient clipping | Norm 0.1 |
| Batch size | 2 |
| Epochs | 5 with BCE; 3 with Focal Loss (stopped early because of Colab time limits) |
| Hardware | Google Colab, Tesla T4 |

## Results

Same validation image, ground truth and predictions of the two models:

<table>
  <tr>
    <td width="33%" align="center"><img src="assets/ground_truth.jpg" alt="Ground truth: one train"></td>
    <td width="33%" align="center"><img src="assets/prediction_bce.jpg" alt="BCE model predictions"></td>
    <td width="33%" align="center"><img src="assets/prediction_focal.jpg" alt="Focal Loss model predictions"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Ground truth</b></sub></td>
    <td align="center"><sub><b>BCE</b>, after 5 epochs</sub></td>
    <td align="center"><sub><b>Focal Loss</b>, after 3 epochs</sub></td>
  </tr>
</table>

Both models find the train, but after a few epochs neither is clean yet.
The BCE model outputs many large, overlapping boxes with wrong labels (*boat*, *chair*, *dining table*) at low confidence, the typical effect of easy background anchors dominating training.
The Focal Loss model, trained for fewer epochs, already concentrates its boxes around the train and the objects on the platform, but still keeps many redundant low-score candidates.

> [!NOTE]
> The comparison is qualitative: no mAP was computed, and both models are far from convergence (the paper trains for about 90 000 iterations with batch size 16 on COCO).
> A longer training run, a higher score threshold and an mAP evaluation would be the natural next steps.

## Repository structure

| File | Content |
|---|---|
| [`assignment1_RetinaNet_FINAL.ipynb`](assignment1_RetinaNet_FINAL.ipynb) | Main notebook: data pipeline, model, BCE and Focal Loss training, visualization |
| [`assignment1_retinanet_FINAL.py`](assignment1_retinanet_FINAL.py) | Python export of the notebook |
| [`AI_RetinaNet_Final_Report.pdf`](AI_RetinaNet_Final_Report.pdf) | Report: dataset preparation, architecture, losses and comparison |
| [`assets/`](assets) | Figures used in this README |

## Running the notebook

1. Open `assignment1_RetinaNet_FINAL.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Run the cells in order: download VOC2007, build the datasets and dataloaders, then train with BCE and with Focal Loss.
3. Each training run saves a checkpoint (`model_final_BCE.pt`, `model_final_FL.pt`). Copy them to Google Drive, since the Colab disk is erased between sessions.
4. To reload a model on another device, rebuild the network and use `load_state_dict(...)` with `map_location`, then move it with `.to(device)`.

## Reference

Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017).
*Focal Loss for Dense Object Detection.* ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)

---

<div align="center">
<sub>Alexandre Folleas · CSE4007 Artificial Intelligence · Hanyang University · April 2026</sub>
</div>
