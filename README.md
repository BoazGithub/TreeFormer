# <h1 align="center">🌳 TreeFormer</h1>

# <h3 align="center">TreeFormer: Cross-Dual-Stream Framework for High-Resolution Forest Canopy Height Estimation from Multimodal Remote Sensing</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/License-Research-green?style=for-the-badge" alt="License">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Under%20Review-yellow?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/badge/RMSE-3.17%20m-orange?style=for-the-badge" alt="RMSE">
  <img src="https://img.shields.io/badge/R%C2%B2-0.691-red?style=for-the-badge" alt="R2">
</p>

<p align="center">
  <strong>✨ Official PyTorch Implementation ✨</strong>
</p>

<p align="center">
  <a href="#-key-features">Key Features</a> •
  <a href="#%EF%B8%8F-architecture-and-paper-mapping">Architecture</a> •
  <a href="#-installation">Getting Started</a> •
  <a href="#-data-layout">Data</a> •
  <a href="#-results">Results</a> •
  <a href="#-citation">Citation</a>
</p>

---

## 📢 Latest News

```diff
+ 🚀 2026: Code released
+ 🌍 2026: sKwanda3D_V1 benchmark (RGB, NIR and LiDAR-derived CHM patches, 0.5 m) described in the manuscript
```

---

## 👥 Authors

**Boaz Mwubahimana**¹ · **Dingruibo Miao**¹ · **Yan Jianguo**¹ · **Hongruixuan Chen**² · **Jian Song**² · **Le Ma**¹ ·
**Chamini Mirandu**¹ · **Remy Dukundane**³ · **Chantal Umutoni**⁴ · **Swalpa Kumar Roy**⁵ · **Zhuohong Li**⁶ ·
**Xiao Huang**⁷ · **Dalei Hao**⁸ · **Maurice Mugabowindekwe**⁹ · **Ruisheng Wang**¹⁰

### 🏛️ Affiliations

1. State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), Wuhan University, China
2. Graduate School of Frontier Sciences, University of Tokyo, Japan
3. College of Engineering, Carnegie Mellon University, USA
4. Faculty of Science and Information Technology, INES Ruhengeri, Rwanda
5. Department of Computer Science and Engineering, Alipurduar Government Engineering and Management College, India
6. Nicholas School of the Environment, Duke University, USA
7. Department of Environmental Sciences, Emory University, USA
8. School of Resource and Environmental Sciences, Wuhan University, China
9. Department of Geosciences and Natural Resource Management, University of Copenhagen, Denmark
10. School of Architecture and Urban Planning, Shenzhen University, China

---

## 📖 Abstract

Canopy height is a fundamental structural attribute of forests, supporting biomass estimation, carbon accounting,
biodiversity assessment and ecosystem monitoring. **TreeFormer** is a dual-stream CNN–Transformer framework that
integrates RGB, near-infrared and LiDAR-derived observations through adaptive multimodal feature learning for dense
canopy-height regression at 0.5 m. We also introduce **sKwanda3D_V1**, a benchmark of co-registered RGB, NIR and
LiDAR-derived image patches covering diverse urban and peri-urban environments.

### 🔑 Key Innovation

- **Dual-stream encoder**: residual CNN stream with large-kernel depth-wise decomposition plus a Context-Aware ViT (CAVTM) with sparse selective gating
- **Adaptive Global Context Fusion**: learned cross-stream gating that closes the local–global gap
- **FDBM and EICM**: gradient-disparity boosting and explicit edge-informed modulation for sharp canopy boundaries
- **Multi-objective loss**: height regression, edge supervision and auxiliary decoder supervision

---

## 🎯 Key Features

| Problem | Component | Code |
|---|---|---|
| 📏 Scale diversity | Residual CNN stream (ResNet-34) with large-kernel depth-wise (DW) decomposition | `models/encoder.py: CNNStream`, `models/layers.py: LargeKernelDW` |
| 🧩 Token redundancy | CAVTM: multi-head attention with sparse selective gating | `models/encoder.py: SparseGatedAttention, CAVTM` |
| 🔗 Local–global gap | Adaptive Global Context Fusion | `models/encoder.py: AdaptiveFusion` |
| 🔷 Edge–background ambiguity | FDBM and EICM | `models/fdbm.py`, `models/decoder.py` |

### 🏆 Performance Highlights (SW Kigali test set, as reported in the manuscript)

| Metric | TreeFormer | Strongest baseline | Baseline |
|---|---|---|---|
| 📊 RMSE (m) ↓ | **3.17** | 3.33 | Swin Transformer Windows |
| 📈 R² ↑ | **0.691** | 0.658 | Swin Transformer Windows |
| 📐 MAE (m) ↓ | **2.87** | 3.02 | Swin Transformer Windows |

Numbers are those reported in the manuscript. Retrained results may differ with hardware, data version and seed.
The released code has not been used to regenerate them; pretrained weights will be released upon publication.

---

## 🏗️ Architecture and paper mapping

```
input B×C×H×W ──┬─ CNN stream (ResNet-34 + DW)  ─ s0..s4 (strides 2,4,8,16,32)
                └─ CAVTM (patch 16, sparse gated attention) ─ tokens at stride 16
                     └─ AdaptiveFusion at strides 16 and 32:  σ(Conv1×1(Cat)) ⊙ Cat  → 1×1 projection
s1..s4 ── FDBM (3 progressive iterations on the gradient-disparity map) ──┐
                                                                         ▼
U-Net decoder (strides 16, 8, 4, 2) ── EICM: Ê = σ(Conv3×3(F_L)),  F_l ← F_l ⊙ (1 + β·Ê),  β learnable (0.5)
  ├─ multi-scale fusion → Conv3×3-BN-ReLU → Conv1×1 → height map (metres)
  ├─ edge logits (supervised by height-discontinuity edges)
  └─ auxiliary height heads on the three coarse decoder levels
```

| Paper | Code |
|---|---|
| Eq. (1)–(2) streams | `CNNStream`, `CAVTM` |
| Eq. (3)–(4) adaptive fusion | `AdaptiveFusion(mode="adaptive")` |
| Eq. (10)–(14) FDBM | `FDBM`, `disparity_map` |
| Eq. (15)–(18) EICM and height head | `EICMDecoder` |
| Eq. (19)–(22) loss, (α, β, γ) = (1.0, 0.5, 0.3) | `losses/losses.py: TreeFormerLoss` |
| Metrics (RMSE, MAE, R², F1, mIoU at 2 m) | `metrics/metrics.py: HeightMetrics` |

---

## ⚙️ Installation

```bash
git clone https://github.com/BoazGithub/TreeFormer.git
cd TreeFormer
conda create -n treeformer python=3.10 -y && conda activate treeformer
pip install torch --index-url https://download.pytorch.org/whl/cu121     # pick your CUDA
pip install -r requirements.txt
pytest -q tests                                                            # CPU smoke tests
```

---

## 📊 Data layout

```
data/sKwanda3D_V1/
├── images/<stem>.tif     H×W×C image; bands in a fixed order, e.g. R, G, B, NIR[, LiDAR-derived band]
├── chm/<stem>.tif        H×W float32 canopy height model in metres (DSM − DTM)
├── patches.csv           name,x,y   (patch centre; written by tools/make_patches.py)
└── splits/{train,val,test}.txt
```

```bash
# 1) 512×512 patches, 50 % overlap, from aligned scene rasters
python tools/make_patches.py --images raw/images --chm raw/chm --out data/sKwanda3D_V1
# 2) spatially blocked 70/15/15 split with a buffer between splits
python tools/make_splits.py --csv data/sKwanda3D_V1/patches.csv --out data/sKwanda3D_V1/splits --patch-m 256 --buffer 500
# 3) band statistics of the training split -> data.mean / data.std in the config
python tools/compute_stats.py --root data/sKwanda3D_V1 --split data/sKwanda3D_V1/splits/train.txt --bands 0 1 2 3 4
```

`make_splits.py` drops patches whose footprint lies closer than `--buffer` metres to a patch of another split and
prints the achieved split sizes and the minimum distance between splits. With a small study area the buffer removes
a large share of the patches; reduce `--block` for finer control of the split ratios.

Edge labels are derived on the fly from the CHM (`edge_from_chm`): a pixel is an edge if its height differs by more
than `data.edge_threshold` (2 m) from a neighbour (`edge_mode: discontinuity`), or by Canny on the scaled height
(`edge_mode: canny`).

---

## 🎓 Training

```bash
python train.py --config configs/treeformer_skwanda3d.yaml
python train.py --config configs/treeformer_skwanda3d.yaml --resume work_dirs/treeformer_skwanda3d/last.pth
```

AdamW, cosine decay, early stopping on validation RMSE, best weights restored. Checkpoints store the model
configuration, the band selection and the normalisation statistics (`meta`).

> **Defaults that are not in the paper.** Values marked `[default]` in `configs/treeformer_skwanda3d.yaml`
> (optimiser, learning rate, batch size, ViT width/depth, DW kernel size, auxiliary-level weights, …) are not stated
> in the manuscript. Replace them by the settings of your own runs before reporting numbers.

### Reproducing the ablations (every ablation is a command-line override)

| Configuration | Override |
|---|---|
| CNN only (baseline) | `model.encoder_mode=cnn model.use_fdbm=false model.use_eicm=false loss.beta=0 loss.gamma=0` |
| + dual stream (plain ViT) | `model.vit_gated=false model.topk_ratio=1.0 model.use_fdbm=false model.use_eicm=false loss.beta=0 loss.gamma=0` |
| + CAVTM | `model.use_fdbm=false model.use_eicm=false loss.beta=0 loss.gamma=0` |
| + FDBM | `model.use_eicm=false loss.beta=0 loss.gamma=0` |
| Full model | *(default)* |
| ViT only | `model.encoder_mode=vit` |
| Fusion: concatenation / addition | `model.fusion=concat` / `model.fusion=add` |
| FDBM iterations 1 / 5 | `model.fdbm_iters=1` / `model.fdbm_iters=5` |
| No large-kernel DW | `model.use_dw=false` |
| Dense attention | `model.topk_ratio=1.0` |
| ViT patch 8 / 32 | `model.patch_size=8` / `model.patch_size=32` |
| Loss: height only | `loss.beta=0 loss.gamma=0` |
| Loss: height + edge | `loss.gamma=0` |
| Modalities: RGB / RGB+NIR | `data.bands=[0,1,2] model.in_channels=3` / `data.bands=[0,1,2,3] model.in_channels=4` |

---

## 🧪 Evaluation, zero-shot transfer and inference

```bash
python test.py --config configs/treeformer_skwanda3d.yaml --checkpoint work_dirs/treeformer_skwanda3d/best.pth

# zero-shot transfer: the source checkpoint on a new region; bands, normalisation and model settings come from
# the checkpoint, nothing is re-normalised, fine-tuned or re-thresholded
python test.py --config configs/treeformer_brisbane.yaml --checkpoint work_dirs/treeformer_skwanda3d/best.pth

# wall-to-wall mapping with Hann-blended overlapping tiles (GeoTIFF with the input's georeferencing)
python inference.py --config configs/treeformer_skwanda3d.yaml --checkpoint work_dirs/treeformer_skwanda3d/best.pth \
    --input scene.tif --output results/scene --tile 512 --overlap 0.5

# independent validation against GEDI L2A RH98 (98th percentile of the prediction in a 12.5 m radius)
python tools/gedi_validation.py --height results/scene_height.tif --gedi gedi_l2a.csv --out gedi_stats.json
```

Metrics are pooled over all valid pixels (`HeightMetrics`): RMSE, MAE, bias, R² = 1 − SSE/SST about the pooled
reference mean, and Precision / Recall / F1 / mIoU on canopy masks (height > 2 m). Pixels with NaN or `nodata`
reference are ignored in the loss and in every metric.

### Cost

```bash
python benchmark.py --config configs/treeformer_skwanda3d.yaml --batch-size 8
```

`thop` reports multiply–accumulate operations (MACs) of convolution and linear layers only. The two token–token
matrix products of self-attention are not counted, so `benchmark.py` adds them analytically
(`2·N²·dim` per block) and prints MACs and FLOPs (= 2 × MACs) separately. State which convention a table uses.
Latency is measured with random weights on random input; it does not depend on the learned prediction.

Measured for the default configuration (one 512 × 512 × 5 patch): **48.4 M parameters**, 57.4 G MACs (thop) +
6.4 G attention MACs = 63.8 G MACs (127.6 GFLOPs). The manuscript reports 52.8 M parameters and 287.6 GFLOPs for
TreeFormer; the architectural hyper-parameters behind those numbers (ViT width and depth, decoder width) are not
given, so adjust `model.*` to your trained model and re-run `benchmark.py` before quoting cost.

---

## Implementation notes (where the paper leaves a choice)

- **Input channels.** The cost table of the paper lists 512 × 512 × 5 inputs. `data.bands` selects the bands and
  must match `model.in_channels`. The reference CHM is itself derived from the LiDAR survey: a LiDAR-derived input
  band must not contain the reference height (use intensity or return density, not DSM/CHM).
- **FDBM.** Implemented as in Eq. (10)–(14): the disparity map is the spatial-gradient magnitude of the features,
  and the attention at iteration *t* is computed from the current estimate while the residual always starts from the
  input. Algorithm 1 of the paper instead writes the disparity as |F_cnn − F_vit|; that variant is not implemented.
- **CAVTM.** Sparse selection keeps, for each query, the top ⌈`topk_ratio`·N⌉ keys (the rest are masked before the
  softmax); the selective gate is a learned sigmoid per head and token. `topk_ratio=1` and `vit_gated=false`
  give a plain ViT.
- **DW decomposition.** A k×k depth-wise kernel is factorised into (1×k) and (k×1) depth-wise convolutions plus a
  point-wise mix, applied residually after each ResNet stage.
- **EICM.** The edge map is predicted from the finest decoder level and modulates all four decoder levels; the
  four levels are reduced to `lateral` channels and concatenated at stride 2 before the height head.
- **Uncertainty.** The manuscript mentions uncertainty estimates; no formulation is given, and none is implemented.
- **Random initialisation.** No pretrained weights are used for TreeFormer.

---

## Tests

`pytest -q tests` (22 tests, all passing on CPU with PyTorch 2.15) checks output shapes (including sizes that are not multiples of 32), every ablation switch,
that dense attention equals a reference implementation, FDBM gradients on flat maps, that masked pixels do not affect
the loss, edge labels, metric values and batch-size invariance, dataset/augmentation consistency, exact blending of
the sliding-window predictor, and a short training run that must lower the loss.

---

## Repository structure

```
TreeFormer/
├── configs/treeformer_skwanda3d.yaml · treeformer_brisbane.yaml
├── treeformer/
│   ├── models/   encoder.py · fdbm.py · decoder.py · treeformer.py · layers.py
│   ├── losses/   losses.py (TreeFormerLoss, edge_from_chm)
│   ├── data/     dataset.py (CanopyHeightDataset, Augmentor)
│   ├── metrics/  metrics.py (HeightMetrics)
│   ├── engine/   trainer.py · evaluator.py · predictor.py
│   └── utils/    config.py · misc.py
├── tools/        make_patches.py · make_splits.py · compute_stats.py · gedi_validation.py
├── tests/test_smoke.py
├── train.py · test.py · inference.py · benchmark.py
└── requirements.txt
```

## 📝 Citation

The paper is under review; a BibTeX entry will be added upon publication.


