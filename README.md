# TreeFormer

**Canopy height estimation from RGB-NIR imagery with sparse context and edge-aware refinement**

Official PyTorch implementation of TreeFormer. The manuscript is under review.

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/Status-Under%20Review-yellow?style=flat-square)

---

## Overview

Canopy height is a continuous quantity, and a useful height map must be accurate in metres
across both dense forest and open urban fabric. TreeFormer predicts canopy height directly
from four-band imagery at 0.5 m resolution (red, green, blue and near-infrared). A
ResNet-34 **local stream** captures fine texture and crown detail. A sparse, context-aware
transformer, the **context stream**, reasons about the wider scene. An adaptive fusion
module blends the two, and two refinement modules sharpen the result:
a **feature disparity booster** that emphasises sharp changes in the response, and an
**edge-informed head** that predicts crown borders and uses them to refine the final features.

LiDAR canopy height models (CHM) are used only as supervision and as the reference for
evaluation. They are not an input to the network.

---

## Key Features

| Module | File | Role |
|---|---|---|
| `LocalResNetEncoder` | `treeformer/models/backbone.py` | Local detail from four bands, with ImageNet initialisation |
| `ContextAwareViTModule` | `treeformer/models/cavtm.py` | Sparse global context over the deepest feature map |
| `AdaptiveGlobalContextFusion` | `treeformer/models/agcf.py` | Attention map over the stacked local and context features |
| `FeatureDisparityBoosting` | `treeformer/models/fdbm.py` | Iterative per-channel gradient-disparity attention with a training warm-up |
| `EdgeInformedCanopyHead` | `treeformer/models/eicm.py` | Edge prediction that modulates every decoder level before height regression |
| `SampleAugmenter` | `treeformer/data/augment.py` | Geometric changes shared by image and height, photometric changes on the image only |
| `TreeFormerLoss` | `treeformer/losses.py` | Height, edge and auxiliary terms, each with its own weight |

---

## Architecture

```mermaid
graph TB
    A[Four-band tile<br/>RGB + NIR, 512 x 512] --> B[ResNet-34 local stream<br/>c1 to c5]
    B --> C[CAVTM<br/>sparse context over c5 tokens]
    B --> D[AGCF<br/>adaptive fusion]
    C --> D
    D --> E[Decoder<br/>c4 and c3 skips]
    E --> F[FDBM<br/>gradient-magnitude attention]
    F --> G[Decoder<br/>c2 and c1 skips]
    G --> H[EICM<br/>edge prediction and refinement]
    H --> I[Height map in metres]
    E --> J[Auxiliary head<br/>training only]
```

### Core components

<details>
<summary><b>1. Local stream</b> (<code>treeformer/models/backbone.py</code>)</summary>

The first convolution accepts four bands. Pretrained red, green and blue filters are kept,
and the near-infrared filter starts from their average. The five outputs are the stem
(half resolution) and four residual stages (one quarter to one thirty-second resolution).
</details>

<details>
<summary><b>2. Context stream</b> (<code>treeformer/models/cavtm.py</code>)</summary>

The deepest feature map becomes a grid of tokens. A learned score ranks the tokens, and only
the kept share (default 50 %) attends to one another. Tokens that are not kept pass through
unchanged, which limits memory use on large tiles. The gate weight multiplies each kept
token's attention output, so the score layer learns from the training signal.
</details>

<details>
<summary><b>3. Adaptive fusion</b> (<code>treeformer/models/agcf.py</code>)</summary>

The local and context maps are stacked along the channel axis. A pointwise convolution and a
sigmoid turn the stack into an attention map, which re-weights the stack location by location.
A final pointwise projection returns the width the decoder expects.
</details>

<details>
<summary><b>4. Feature disparity booster</b> (<code>treeformer/models/fdbm.py</code>)</summary>

Each of the `model.fdbm_iterations` refinement steps measures the gradient disparity of every
channel with Sobel filters, turns it into an attention map with a 3 × 3 convolution and a sigmoid,
and adds back a share of the attended features. The share (`model.fdbm_max_step`) ramps up
over the first training steps (`model.fdbm_ramp_steps`), so coarse layout is learned first.
</details>

<details>
<summary><b>5. Edge-informed head</b> (<code>treeformer/models/eicm.py</code>)</summary>

A 3 × 3 convolution on the deepest decoder level predicts an edge map. At every decoder level the
features are scaled by one plus the upsampled edge map, multiplied by `model.edge_modulation`.
All levels are brought to a common resolution, fused, and passed to the height head.
</details>

<details>
<summary><b>6. Objective</b> (<code>treeformer/losses.py</code>)</summary>

The total loss is the sum of three parts:

- a masked mean squared error on canopy height (`loss.height_weight`, default 1.0);
- a masked binary cross-entropy on edges, where an edge is a jump of more than `loss.edge_threshold`
  metres (default 2 m) between neighbouring valid pixels (`loss.edge_weight`, default 0.5);
- a masked mean squared error at every decoder level, against the height map averaged to that level
  (`loss.aux_weight`, default 0.3; `loss.aux_level_weights` sets the level weights).

Pixels without a valid reference height are ignored by every term.
</details>

---

## Datasets

| Dataset | Content | Role |
|---|---|---|
| **sKwanda3D_V1** | About 25,000 patches of 512 × 512 pixels at 0.5 m, covering about 72 km² around Kigali, Rwanda | Training, validation and in-domain testing |
| **SW** | Urban test area | Held-out evaluation (TO CONFIRM split definition) |
| **NW** | Rural test area | Held-out evaluation (TO CONFIRM split definition) |
| **Brisbane** | Resampled from 8–10 m to 0.5 m | Zero-shot transfer |

### Dataset characteristics

**Table 1.** Characteristics and acquisition specifications of the sKwanda3D_V1 benchmark.

| Category | Attribute | Value | Specification |
|---|---|---|---|
| Dataset | Samples | 25k | Co-registered RGB-NIR image and LiDAR-derived canopy height model (CHM) patches, 512 × 512 pixels |
| | Coverage | 72.0 km² | City of Kigali, Rwanda |
| | Spatial resolution | 0.5 m | Ground sampling distance |
| | Elevation | 1389–1818 m | UTM Zone 35S |
| | Canopy height | 0–74.98 m | Refined CHM values; mean ± standard deviation 8.3 ± 5.7 m |
| Partition | Split | 70/15/15 | Training, validation and test |
| | Spatial buffer | 500 m | Separation between partitions |
| RGB | Platform | UAV and aircraft | XMD P231 (45 MP) camera; Matrice 300 RTK UAV |
| | Flight altitude | 250 m AGL | Forward and side overlap 80 % and 70 % |
| NIR | Sensor | MicaSense Altum | Near-infrared band selected for model input |
| LiDAR | System | RIEGL VQ-780i | Full-waveform airborne LiDAR |
| | Point density | 15 points/m² | Ground classification with the Cloth Simulation Filter |
| | Reference label | LiDAR-derived CHM | Digital surface model minus digital terrain model |
| Processing | Software | Python, GDAL, PDAL | Geospatial preprocessing |
| | Edge labels | Height discontinuity | Neighbouring pixels differing by more than 2 m [TO CONFIRM: the manuscript names a Canny detector] |

*Note:* CHM, canopy height model. CSF, Cloth Simulation Filter. DSM, digital surface model. DTM, digital terrain model. RGB-NIR, red, green, blue and near-infrared. UAV, unmanned aerial vehicle. AGL, above ground level. RTK, real-time kinematic. MP, megapixels. GDAL, Geospatial Data Abstraction Library. PDAL, Point Data Abstraction Library. LiDAR-derived CHMs are reference labels and are not model inputs.

### Download

The dataset download link and its DOI will be added upon publication.

### Expected layout

```
data/sKwanda3D_V1/
├── patches/images/<name>.npy    # (4, 512, 512): red, green, blue, near-infrared
├── patches/chm/<name>.npy       # (512, 512): canopy height in metres; negative = no data
└── splits/{train,val,test}.txt  # one patch name per line
```

Patches are stored as NumPy arrays. Keep the splits geographically separated, so that
neighbouring patches from one area do not appear in both training and testing.

---

## Getting Started

### Installation

```bash
git clone https://github.com/BoazGithub/TreeFormer.git
cd TreeFormer
conda create -n treeformer python=3.10 -y
conda activate treeformer
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # choose your CUDA build
pip install -r requirements.txt
pip install -e .
```

`rasterio` is needed only for GeoTIFF input in `inference.py`.

---

## Training

```bash
python train.py --config configs/treeformer_skwanda3d.yaml
python train.py --config configs/treeformer_skwanda3d.yaml --opts data.root=/path/to/sKwanda3D_V1
python train.py --config configs/treeformer_skwanda3d.yaml --resume work_dirs/treeformer_skwanda3d/last.pth
```

Defaults: AdamW with a learning rate of 1e-4 and weight decay of 1e-4 (TO CONFIRM against the
manuscript), cosine decay over 100 epochs, batch size 8, gradient clipping at 1.0, and early
stopping after 15 epochs without a validation RMSE gain. Each run writes `best.pth`, `last.pth`,
`config_used.yaml` and `train.log` to its output folder.

### Reproducing the ablations

Each module is switched off with a command-line override:

| Configuration | Override |
|---|---|
| Local stream only | `model.use_context_stream=false model.use_fdbm=false model.use_eicm=false` |
| Local stream with context (dual-stream) | `model.use_fdbm=false model.use_eicm=false` |
| Without feature disparity booster | `model.use_fdbm=false` |
| Without edge-informed head | `model.use_eicm=false` |
| Full model | (default configuration) |

The mapping between these flags and the manuscript's ablation rows is to be confirmed before release.

---

## Evaluation

```bash
python test.py --checkpoint work_dirs/treeformer_skwanda3d/best.pth --split test
python benchmark.py --config configs/treeformer_skwanda3d.yaml --runs 100
```

Regression measures are RMSE, MAE and R² in metres. Mask measures use canopy pixels, defined as
heights of at least 2 m: precision, recall, F1, intersection over union for canopy and background,
and their mean (mIoU). Baseline networks without a mask head are scored on height maps thresholded
at the same 2 m value.

---

## Inference on Large Scenes

```bash
python inference.py --checkpoint work_dirs/treeformer_skwanda3d/best.pth \
    --input scene.tif --output results/scene --tile 512 --overlap 0.5
```

Overlapping tiles are blended with a soft window, which hides seams between neighbouring tiles.
GeoTIFF input writes a GeoTIFF output with the same georeferencing. NumPy input writes a `.npy` file.

### Python API

```python
import torch
from treeformer import Config, TreeFormer

cfg = Config.from_yaml("configs/treeformer_skwanda3d.yaml")
cfg.model.pretrained_encoder = False          # skip the ImageNet download for a quick check
model = TreeFormer.from_config(cfg.model).eval()

with torch.no_grad():
    outputs = model(torch.rand(1, 4, 512, 512))
height = outputs["height"]                    # shape (1, 1, 512, 512), in metres
```

---

## Results

All numbers below are those reported in the manuscript. Retrained numbers may differ with
hardware, data version and random seed. Figures are exported from the manuscript with
`tools/export_figures.py` into `docs/figures/`.

### Figures

**Figure 1. Graphical abstract.** Multi-platform acquisition, multimodal inputs, learned representations, predictions and validated 3D forest products.

![Figure 1: graphical abstract](docs/figures/fig01_graphical_abstract.png)

**Figure 2. Overall architecture.** Local and contextual representations are extracted from RGB-NIR imagery, fused adaptively, refined, and decoded into a pixel-wise height map. LiDAR CHMs are used only as supervision.

![Figure 2: architecture](docs/figures/fig02_architecture.png)

**Figure 3. Modules of TreeFormer.** (A) Dual-stream encoder. (B) Context-aware ViT module with sparse selective gating. (C) Feature Disparity Boosting Module. (D) Edge-Informed Canopy Height Module.

![Figure 3: modules](docs/figures/fig03_modules.png)

**Figure 4. Study data.** (A) Study area with aerial imagery and reference canopy height products. (B) Multimodal characterization of sKwanda3D_V1.

![Figure 4: study data](docs/figures/fig04_study_data.png)

**Figure 5. Prediction progression** on South-West Kigali (A) and Brisbane (B): input imagery, reference CHM, feature maps and high off-ground feature response.

![Figure 5: prediction progression](docs/figures/fig05_prediction_progress.png)

**Figure 6. Training and uncertainty analysis** on the South-West dataset. (A) Training dynamics over 100 epochs. (B) Loss and MAE with confidence bands. (C) Correlation matrix, metric evolution and loss landscape. (D) Metric distributions across early, middle and late training.

![Figure 6: training dynamics](docs/figures/fig06_training_dynamics.png)

**Figure 7. Cross-dataset performance, error analysis and efficiency.** (A) RMSE, R² and F1 across datasets. (B) Predicted versus true height. (C) Parameters and FLOPs versus accuracy. (D) Canopy height histograms and CDFs. (E, F) Feature maps for South-West Kigali and Brisbane.

![Figure 7: cross-dataset analysis](docs/figures/fig07_cross_dataset.png)

**Figure 8. Predictions across canopy densities.** South-West and North-West Kigali at dense and sparse canopy, Sentinel-2 context with large-area mapping, and large-patch prediction with zoomed detail.

![Figure 8: sparse and dense predictions](docs/figures/fig08_sparse_dense.png)

**Figure 9. Predictions on North-West Kigali and across the study region.** (A) Baseline feature extractors (a–i) and TreeFormer (j) on North-West Kigali. (B) Large-area inference compared with other models.

![Figure 9: North-West baselines and large-area inference](docs/figures/fig09_northwest_baselines.png)

**Figure 10. Ablation studies on the South-West dataset.** (A) RMSE, F1 and mIoU when individual components are removed. (B) Semantic levels and high-canopy segments predicted by the full model. (C) Polar multi-metric views.

![Figure 10: ablation](docs/figures/fig10_ablation.png)

### Tables

**Table 2. Computational complexity** of TreeFormer and baselines, measured on one NVIDIA RTX 6000 Ada GPU with 512 × 512 patches and batch size 8. The strongest baseline is underlined in the manuscript and is marked with * here.

| Architecture | Params (M) | FLOPs (G) | Training (h) | Inference (ms) | Memory (GB) |
|---|---|---|---|---|---|
| Turubanova et al. (2023) | 31.4 | 156.3 | 12.3 | 28.5 | 6.2 |
| Tolan et al. (2024) | 29.5 | 142.7 | 11.8 | 26.1 | 5.8 |
| Pauls et al. (2025) | 41.3 | 198.4 | 16.2 | 35.7 | 7.9 |
| Potapov et al. (2021) | 93.2 | 412.5 | 28.6 | 68.3 | 14.5 |
| Lang et al. (2022) | 27.2 | 124.8 | 15.4 | 31.2 | 6.8 |
| Liu et al. (2023) | 42.6 | 205.9 | 17.3 | 37.2 | 8.1 |
| ViT Attention (ViT-inspired) | 86.1 | 398.2 | 27.3 | 65.8 | 13.8 |
| RMF (ResNet-inspired) | 45.8 | 234.7 | 17.8 | 38.2 | 8.4 |
| DFP (DenseNet-inspired) | 67.3 | 315.6 | 22.1 | 49.7 | 10.9 |
| SAFM (Transformer-inspired) | 58.9 | 278.4 | 20.5 | 44.3 | 9.7 |
| Capsule | 72.4 | 341.2 | 24.7 | 55.6 | 12.1 |
| NAS-inspired | 38.7 | 189.5 | 16.9 | 36.4 | 8.0 |
| FPN-inspired | 49.2 | 247.8 | 19.2 | 41.3 | 9.0 |
| Swin Transformer Windows * | 53.1 | 269.3 | 19.8 | 42.6 | 9.3 |
| ConvNeXt | 48.9 | 241.6 | 18.9 | 40.7 | 8.9 |
| **TreeFormer (ours)** | **52.8** | **287.6** | **18.5** | **42.4** | **9.3** |

*Note:* Params, model parameters in millions. FLOPs, floating-point operations in giga-operations per patch. Training, total training time in hours. Inference, time per patch in milliseconds. Memory, peak GPU memory in gigabytes.

**Table 3. Quantitative comparison on the South-West (SW) test set** (n = 13,200 patches). Mean ± standard deviation. Best result in bold; strongest baseline marked with *.

| Method | Params (M) | RMSE ↓ (m) | R² ↑ | MAE ↓ (m) | F1 ↑ | mIoU ↑ |
|---|---|---|---|---|---|---|
| Turubanova et al. (2023) | 31.4 | 3.69 ± 0.19 | 0.582 ± 0.012 | 3.35 ± 0.17 | 0.750 ± 0.014 | 0.570 ± 0.013 |
| Tolan et al. (2024) | 29.5 | 3.68 ± 0.17 | 0.583 ± 0.011 | 3.34 ± 0.15 | 0.476 ± 0.015 | 0.459 ± 0.012 |
| Pauls et al. (2025) | 41.3 | 3.67 ± 0.16 | 0.585 ± 0.010 | 3.33 ± 0.14 | 0.760 ± 0.013 | 0.461 ± 0.010 |
| Potapov et al. (2021) | 93.2 | 3.66 ± 0.15 | 0.587 ± 0.011 | 3.32 ± 0.12 | 0.378 ± 0.012 | 0.462 ± 0.011 |
| Lang et al. (2022) | 27.2 | 3.65 ± 0.12 | 0.589 ± 0.009 | 3.26 ± 0.09 | 0.579 ± 0.010 | 0.363 ± 0.008 |
| Liu et al. (2023) | 42.6 | 3.40 ± 0.09 | 0.645 ± 0.007 | 3.06 ± 0.09 | 0.685 ± 0.008 | 0.538 ± 0.006 |
| ViT Attention (ViT-inspired) | 86.1 | 3.60 ± 0.13 | 0.601 ± 0.010 | 3.38 ± 0.12 | 0.602 ± 0.011 | 0.472 ± 0.009 |
| RMF (ResNet-inspired) | 45.8 | 3.54 ± 0.10 | 0.615 ± 0.009 | 3.29 ± 0.08 | 0.625 ± 0.010 | 0.488 ± 0.008 |
| DFP (DenseNet-inspired) | 67.3 | 3.49 ± 0.10 | 0.624 ± 0.008 | 3.20 ± 0.09 | 0.641 ± 0.009 | 0.502 ± 0.007 |
| SAFM (Transformer-inspired) | 58.9 | 3.57 ± 0.12 | 0.608 ± 0.009 | 3.35 ± 0.11 | 0.614 ± 0.010 | 0.481 ± 0.008 |
| Capsule | 72.4 | 3.62 ± 0.13 | 0.597 ± 0.010 | 3.44 ± 0.12 | 0.595 ± 0.011 | 0.466 ± 0.009 |
| NAS-inspired | 38.7 | 3.46 ± 0.10 | 0.632 ± 0.008 | 3.17 ± 0.08 | 0.658 ± 0.009 | 0.515 ± 0.007 |
| FPN-inspired | 49.2 | 3.43 ± 0.10 | 0.638 ± 0.008 | 3.14 ± 0.08 | 0.672 ± 0.009 | 0.527 ± 0.007 |
| Swin Transformer Windows * | 53.1 | 3.33 ± 0.09 | 0.658 ± 0.007 | 3.02 ± 0.09 | 0.702 ± 0.008 | 0.552 ± 0.006 |
| ConvNeXt | 48.9 | 3.36 ± 0.09 | 0.652 ± 0.007 | 3.05 ± 0.09 | 0.695 ± 0.008 | 0.545 ± 0.006 |
| **TreeFormer (ours)** | **52.8** | **3.17 ± 0.09** | **0.691 ± 0.008** | **2.87 ± 0.06** | **0.790 ± 0.007** | **0.640 ± 0.006** |

*Note:* RMSE, root mean square error in metres. R², coefficient of determination. MAE, mean absolute error in metres. F1, F1 score on canopy masks thresholded at 2 m. mIoU, mean intersection over union of canopy and non-canopy masks.

**Table 4. Comparison across all test datasets.** Mean ± standard deviation. Best result in bold; strongest baseline marked with *.

| Method | SW RMSE ↓ (m) | SW R² ↑ | NW RMSE ↓ (m) | NW R² ↑ | Brisbane RMSE ↓ (m) | Brisbane R² ↑ |
|---|---|---|---|---|---|---|
| Turubanova et al. (2023) | 3.69 ± 0.19 | 0.582 ± 0.012 | 3.80 ± 0.22 | 0.568 ± 0.013 | 3.88 ± 0.27 | 0.548 ± 0.015 |
| Tolan et al. (2024) | 3.68 ± 0.17 | 0.583 ± 0.011 | 3.78 ± 0.20 | 0.574 ± 0.012 | 3.85 ± 0.24 | 0.554 ± 0.014 |
| Pauls et al. (2025) | 3.67 ± 0.16 | 0.585 ± 0.010 | 3.76 ± 0.18 | 0.581 ± 0.011 | 3.82 ± 0.22 | 0.561 ± 0.013 |
| Potapov et al. (2021) | 3.66 ± 0.15 | 0.587 ± 0.011 | 3.74 ± 0.17 | 0.583 ± 0.010 | 3.80 ± 0.20 | 0.568 ± 0.012 |
| Lang et al. (2022) | 3.65 ± 0.12 | 0.589 ± 0.009 | 3.77 ± 0.15 | 0.585 ± 0.009 | 3.95 ± 0.21 | 0.572 ± 0.011 |
| Liu et al. (2023) | 3.40 ± 0.09 | 0.645 ± 0.007 | 3.59 ± 0.12 | 0.633 ± 0.008 | 3.77 ± 0.18 | 0.615 ± 0.010 |
| ViT Attention (ViT-inspired) | 3.60 ± 0.13 | 0.601 ± 0.010 | 3.82 ± 0.16 | 0.592 ± 0.011 | 3.90 ± 0.20 | 0.578 ± 0.013 |
| RMF (ResNet-inspired) | 3.54 ± 0.10 | 0.615 ± 0.009 | 3.71 ± 0.13 | 0.601 ± 0.010 | 3.81 ± 0.17 | 0.588 ± 0.012 |
| DFP (DenseNet-inspired) | 3.49 ± 0.10 | 0.624 ± 0.008 | 3.67 ± 0.13 | 0.612 ± 0.009 | 3.78 ± 0.17 | 0.595 ± 0.011 |
| SAFM (Transformer-inspired) | 3.57 ± 0.12 | 0.608 ± 0.009 | 3.79 ± 0.15 | 0.598 ± 0.010 | 3.87 ± 0.19 | 0.582 ± 0.012 |
| Capsule | 3.62 ± 0.13 | 0.597 ± 0.010 | 3.81 ± 0.15 | 0.588 ± 0.011 | 3.89 ± 0.19 | 0.574 ± 0.013 |
| NAS-inspired | 3.46 ± 0.10 | 0.632 ± 0.008 | 3.68 ± 0.13 | 0.619 ± 0.009 | 3.80 ± 0.17 | 0.602 ± 0.011 |
| FPN-inspired | 3.43 ± 0.10 | 0.638 ± 0.008 | 3.64 ± 0.13 | 0.626 ± 0.009 | 3.74 ± 0.17 | 0.608 ± 0.011 |
| Swin Transformer Windows * | 3.33 ± 0.09 | 0.658 ± 0.007 | 3.50 ± 0.12 | 0.645 ± 0.008 | 3.68 ± 0.18 | 0.628 ± 0.010 |
| ConvNeXt | 3.36 ± 0.09 | 0.652 ± 0.007 | 3.52 ± 0.12 | 0.640 ± 0.008 | 3.71 ± 0.18 | 0.622 ± 0.010 |
| **TreeFormer (ours)** | **3.17 ± 0.09** | **0.691 ± 0.008** | **3.26 ± 0.09** | **0.682 ± 0.008** | **3.44 ± 0.12** | **0.668 ± 0.009** |

*Note:* SW, South-West Kigali (in-domain). NW, North-West Kigali (rural forest). Brisbane, Australia (zero-shot transfer).

**Table 5. Ablation of TreeFormer components on the SW test set.** [TO CONFIRM: the Full row differs in F1 and mIoU from the Edge-Informed row although its component flags are identical. Resolve by rerun or explanation before release.]

| Configuration | Dual-stream | CAVTM | FDBM | EICM | RMSE ↓ (m) | R² ↑ | Prec. ↑ | Rec. ↑ | F1 ↑ | mIoU ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (CNN only) | ✗ | ✗ | ✗ | ✗ | 3.69 | 0.582 | 51.5 | 59 | 55 | 43 |
| + Dual-stream | ✓ | ✗ | ✗ | ✗ | 3.63 | 0.595 | 54.5 | 62 | 58.5 | 46.5 |
| + Context-aware ViT | ✓ | ✓ | ✗ | ✗ | 3.58 | 0.605 | 56.5 | 64 | 60.5 | 48.5 |
| + Feature disparity | ✓ | ✓ | ✓ | ✗ | 3.50 | 0.623 | 59 | 67 | 64.5 | 52.5 |
| + Edge-informed | ✓ | ✓ | ✓ | ✓ | 3.43 | 0.638 | 61 | 70 | 68.5 | 56.5 |
| **TreeFormer (Full)** | ✓ | ✓ | ✓ | ✓ | **3.17** | **0.691** | 61 | 73.0 | **79.0** | **64.0** |

*Note:* CAVTM, Context-Aware Vision Transformer Module. FDBM, Feature Disparity Boosting Module. EICM, Edge-Informed Canopy Height Module. Prec., precision. Rec., recall. ✓ included, ✗ absent.

**Table 6. Training and validation statistics on the SW dataset.** Mean ± standard deviation over epochs.

| Metric | Training | Validation | CV (%) |
|---|---|---|---|
| Loss | 0.023 ± 0.014 | 0.031 ± 0.017 | 57.1 |
| MAE (m) | 2.78 ± 1.07 | 3.28 ± 1.47 | 38.8 |
| RMSE (m) | 3.91 ± 1.31 | 4.47 ± 1.71 | 34.1 |
| **R²** | **0.723 ± 0.115** | **0.618 ± 0.123** | **19.9** |

*Note:* CV, coefficient of variation across training epochs (lower indicates more stable training).

---

## Repository Structure

```
TreeFormer/
├── configs/treeformer_skwanda3d.yaml
├── treeformer/
│   ├── models/      backbone.py · cavtm.py · agcf.py · fdbm.py · eicm.py · treeformer.py · layers.py
│   ├── data/        augment.py · dataset.py
│   ├── engine/      trainer.py · evaluator.py · predictor.py · checkpoint.py
│   ├── utils/       config.py · misc.py
│   ├── losses.py
│   └── metrics.py
├── tests/           test_model.py · test_metrics.py
├── tools/           export_figures.py
├── docs/figures/    PNG figures used by this README
├── train.py · test.py · inference.py · benchmark.py
├── requirements.txt · pyproject.toml
└── README.md
```

---

## Implementation Notes

- **Mixed precision.** Enabled on CUDA devices by `experiment.amp`. The gradient scaler and gradient clipping
  are applied in the usual order, after unscaling.
- **Reproducibility.** Seeds are set for Python, NumPy and PyTorch. Checkpoints store the full configuration,
  including the band statistics, so evaluation and inference reproduce the training-time normalisation.
- **Ignored pixels.** Negative or non-finite reference heights are treated as no data and excluded from the loss,
  the metrics and the edge target.
- **Grid size.** `model.grid_size` must equal the tile size divided by 32. Other sizes are accepted, because the
  position grid is interpolated.
- **Augmentation.** Training samples receive random mirrors, rotations within ±15°, and scaling between 0.8 and 1.2,
  applied identically to the image, height map and validity mask. Brightness, contrast, gamma and noise changes
  touch only the image bands. Raw bands are divided by `data.reflectance_scale` before use. The manuscript names
  Albumentations; this code uses torchvision equivalents instead.
- **Predictions.** Height predictions are clipped at zero before scoring and before writing outputs.

---

## Citation

The paper is under review. A BibTeX entry will be added upon publication.

```bibtex
@article{mwubahimana2026treeformer,
  author  = {Mwubahimana, Boaz and Miao, Dingruibo and Yan, Jianguo},
  title   = {TreeFormer: [TO CONFIRM FINAL TITLE]},
  journal = {[TO CONFIRM JOURNAL]},
  note    = {Under review},
  year    = {2026}
}
```

---

## Acknowledgments

[TO CONFIRM: funding agencies and grant numbers.] We acknowledge the State Key Laboratory of
Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), Wuhan University,
for computing and research support.

---

## Contact

- **Boaz Mwubahimana**: [m.boaz@whu.edu.cn](mailto:m.boaz@whu.edu.cn)
- **Dingruibo Miao** (corresponding author): [miaodrb@whu.edu.cn](mailto:miaodrb@whu.edu.cn)
- **Yan Jianguo** (corresponding author): [jgyan@whu.edu.cn](mailto:jgyan@whu.edu.cn)

Questions and bug reports: please open an [issue](https://github.com/BoazGithub/TreeFormer/issues).

---

## License

[TO CONFIRM licence terms.] Until a licence file is added, the code is released for non-commercial
research use. For commercial applications, please contact the corresponding authors.
