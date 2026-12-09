# Satellite Image Recovery Using Low-Rank Tensor Decomposition

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: Sentinel-2 L2A](https://img.shields.io/badge/Data-Sentinel--2%20L2A-005596)](https://dataspace.copernicus.eu/)

> **Spatially Regularized Tensor Train (TV-TT) and Tensor Ring (TV-TR) completion for recovering cloud-contaminated multispectral Sentinel-2 satellite imagery.**

---

## Overview

Optical remote sensing observations are frequently obstructed by clouds and missing sensor pixels, limiting downstream applications in agriculture, disaster response, and environmental monitoring. Standard low-rank tensor completion methods (such as **TR-ALS** and **TT-WOPT**) rely purely on global multilinear rank constraints and fail severely across contiguous cloud masks—where missing regions lack local spatial support and optimization produces severe oscillation and unphysical reflectance values outside `[0, 1]`.

This project introduces **2D Total Variation (TV) spatial regularization** directly into gradient-based tensor network optimization:
- **TV-TT**: Tensor Train Weighted Optimization with isotropic/anisotropic 2D Total Variation (`src/future_work.py`)
- **TV-TR**: Tensor Ring Weighted Optimization with 2D Total Variation (`src/tv_tr_experiment.py`)
- **Adaptive-TT**: SVD singular-value energy-based rank selection (`src/future_work.py`)

Under a **30% contiguous cloud occlusion** scenario on Sentinel-2 imagery, **TV-TR** achieves **13.56 dB PSNR** (+11.24 dB over TR-ALS) and **completely eliminates all 2,143 unphysical reflectance artifacts**.

---

## Visual Highlights

### Contiguous Cloud Recovery Comparison (Sentinel-2 B04 Red Band)

![TV-TR vs Baselines Cloud Recovery](results/figures/tv_tr_cloud_comparison.png)

### Impact of 2D Spatial Total Variation Across Tensor Architectures

![Spatial Regularization Generalization](results/figures/spatial_regularization_generalization.png)

### RGB Baseline Overview (20% Random Missing Entries)

![RGB Overview Comparison](results/figures/rgb_overview_comparison.png)

---

## Interactive Web App & Deployment

An interactive, user-friendly **Streamlit** web application ([`app.py`](app.py)) is included so anyone can test cloud removal in a browser on the bundled Sentinel-2 imagery or their own uploaded PNG/JPG images.

### Run Locally

```bash
streamlit run app.py
```

### Deploy Live on Streamlit Community Cloud (Free)

1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select repository `mahi-404/satellite_imagerecovery`, branch `main`, and main file path `app.py`.
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` and launches the live interactive lab automatically.

---

## Repository Structure

```text
.
├── app.py                                 # Interactive Streamlit Web App
├── .streamlit/config.toml                 # Streamlit theme & server configuration
├── README.md                              # Project documentation and benchmark summary
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Git ignore rules
│
├── dataset/                               # Cropped 500x500 Sentinel-2 Level-2A GeoTIFF bands
│   ├── B02.tif                            # Blue band (490 nm, 10 m)
│   ├── B03.tif                            # Green band (560 nm, 10 m)
│   ├── B04.tif                            # Red band (665 nm, 10 m)
│   └── B08.tif                            # Near-Infrared band (842 nm, 10 m)
│
├── src/                                   # Source code and experiment pipelines
│   ├── tensor_ring.py                     # Baseline pipeline: Mean-Fill, TR-ALS, TT-WOPT
│   ├── future_work.py                     # TV-TT, Adaptive-TT, cloud mask experiments & plots
│   ├── tv_tr_experiment.py                # TV-TR vs TR-WOPT / TR-ALS / TV-TT / TT-WOPT benchmark
│   ├── run_tree_methods.py                # Secondary RGB generalization benchmark (tree image)
│   ├── cloud_clear_final.py               # Unclipped artifact vs TV-regularized figure script
│   ├── cloud_clear_novelty.py             # Zoomed crop & 1D signal profile visualization
│   ├── cloud_final_plot.py                # Multi-panel cloud recovery summary figure
│   ├── cloud_visualization.py             # Detailed band-wise error and convergence plots
│   └── extract_patches.py                 # CLI utility to extract patches from full scenes
│
├── results/                               # Precomputed metrics and figures
│   ├── metrics.csv                        # Phase 1 baseline metrics (20% random mask)
│   ├── full_metrics.csv                   # Extended 5-method comparison metrics
│   ├── tv_tr_cloud_metrics.csv            # 30% contiguous cloud occlusion benchmark
│   ├── cloud_novelty_metrics.csv          # TT-WOPT vs TV-TT cloud gradient & PSNR summary
│   ├── tree_occlusion_metrics.csv         # Tree RGB: 30% contiguous occlusion metrics
│   ├── tree_random_missing_metrics.csv    # Tree RGB: 20% random missing metrics
│   └── figures/                           # Generated PNG visualizations (23 figures)
│
├── report/
│   └── Report.docx                        # Full project report
│
└── slides/
    └── Phase3_Final_Tensor_Presentation.pptx  # Final presentation deck
```

---

## Dataset & Preprocessing

- **Source**: Copernicus **Sentinel-2 Level-2A** multispectral imagery (10 m spatial resolution, EPSG:32643).
- **Spectral Bands**: `B02` (Blue, 490 nm), `B03` (Green, 560 nm), `B04` (Red, 665 nm), `B08` (NIR, 842 nm).
- **Sample Data**: `dataset/` provides pre-extracted `500 × 500` GeoTIFF patches from the interior of the full `10980 × 10980` scene so all scripts run immediately without downloading multi-gigabyte tiles.
- **Experiment Tensor**: A `64 × 64 × 4` multispectral patch is extracted (`PATCH_SIZE = 64`) and normalized per band to `[0, 1]` using 2%–98% percentile contrast stretching.

---

## Methods Implemented

| Method | Architecture | Regularization | Implementation |
| :--- | :--- | :--- | :--- |
| **Mean-Fill** | Band-wise mean imputation | None | [`src/tensor_ring.py`](src/tensor_ring.py) |
| **TR-ALS** | Tensor Ring (ALS + SVD init) | Tikhonov (`λ = 1e-5`) | [`src/tensor_ring.py`](src/tensor_ring.py) |
| **TR-WOPT** | Tensor Ring (Adam) | L2 Core (`λ = 1e-5`) | [`src/tv_tr_experiment.py`](src/tv_tr_experiment.py) |
| **TT-WOPT** | Tensor Train (Adam) | L2 Core (`λ = 1e-5`) | [`src/tensor_ring.py`](src/tensor_ring.py) |
| **Adaptive-TT** | Tensor Train (SVD energy rank selection) | L2 Core (`λ = 1e-5`) | [`src/future_work.py`](src/future_work.py) |
| **TV-TT (Proposed)** | Tensor Train (Adam) | L2 Core + 2D Spatial TV (`λ_TV = 0.05`) | [`src/future_work.py`](src/future_work.py) |
| **TV-TR (Proposed)** | Tensor Ring (Adam) | L2 Core + 2D Spatial TV (`λ_TV = 0.05`) | [`src/tv_tr_experiment.py`](src/tv_tr_experiment.py) |

---

## Getting Started

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/mahi-404/satellite_imagerecovery.git
cd satellite_imagerecovery
pip install -r requirements.txt
```

### 2. Run Baseline Experiments (Mean-Fill, TR-ALS, TT-WOPT)

```bash
python src/tensor_ring.py
```

Generates `results/metrics.csv`, GeoTIFF reconstructions, and baseline comparison figures.

### 3. Run TV-TT, Adaptive-TT & Contiguous Cloud Experiments

```bash
python src/future_work.py
```

Generates `results/future_work/` outputs including `full_metrics.csv`, `cloud_novelty_metrics.csv`, convergence plots, and cached cloud tensors (`cloud_data.pkl`, `cloud_data_best.pkl`).

### 4. Run TV-TR Generalization Benchmark

```bash
python src/tv_tr_experiment.py
```

Evaluates `TR-ALS`, `TR-WOPT`, `TV-TR`, `TT-WOPT`, and `TV-TT` under 30% contiguous cloud masking and 20% random missing pixels, writing `results/future_work/tv_tr_cloud_metrics.csv` and comparison plots.

### 5. Standalone Cloud Visualization Scripts *(after Step 3)*

```bash
python src/cloud_clear_final.py
python src/cloud_clear_novelty.py
python src/cloud_final_plot.py
python src/cloud_visualization.py
```

### 6. Optional Utilities

- **Extract patches from full-resolution Sentinel-2 scenes (`10980 × 10980`)**:
  ```bash
  python src/extract_patches.py --input-dir /path/to/raw_bands --output-dir dataset --patch-size 500
  ```
- **Run secondary RGB natural-image benchmark** (requires `tree.jpeg`):
  ```bash
  python src/run_tree_methods.py --image path/to/tree.jpeg
  ```

---

## Key Benchmark Results

### 1. 30% Contiguous Cloud Occlusion (`results/tv_tr_cloud_metrics.csv`)

| Method | Family | Spatial Regularization | RMSE ↓ | MAE ↓ | PSNR (dB) ↑ | Unphysical Pixels ↓ | Mean Gradient ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TR-ALS | Tensor Ring | None (Tikhonov) | 0.76604 | 0.53081 | 2.32 | 2,143 | 0.3131 |
| TR-WOPT | Tensor Ring | None (L2 Core) | 0.33710 | 0.24370 | 9.44 | 1,002 | 0.1251 |
| TT-WOPT | Tensor Train | None (L2 Core) | 0.46969 | 0.31101 | 6.56 | 945 | 0.0861 |
| **TV-TT (Proposed)** | Tensor Train | 2D Total Variation | 0.24528 | 0.18996 | 12.21 | 62 | 0.0318 |
| **TV-TR (Proposed)** | Tensor Ring | 2D Total Variation | **0.20979** | **0.16760** | **13.56** | **0** | **0.0271** |

- **TV-TR** achieves **+11.24 dB PSNR** over TR-ALS and **+4.12 dB PSNR** over unregularized TR-WOPT while reducing unphysical out-of-range (`< 0` or `> 1`) pixels to **0**.

### 2. 20% Random Missing Entries — Phase 1 Baselines (`results/metrics.csv`)

| Method | RMSE ↓ | MAE ↓ | PSNR (dB) ↑ | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| Mean-Fill | 0.29466 | 0.25149 | 10.61 | 0.001 |
| TT-WOPT | 0.10889 | 0.07853 | 19.26 | 7.154 |
| **TR-ALS** | **0.05139** | **0.03814** | **25.78** | 0.887 |

### 3. Secondary RGB Generalization — 30% Contiguous Occlusion (`results/tree_occlusion_metrics.csv`)

| Method | RMSE ↓ | PSNR (dB) ↑ | Unphysical Pixels ↓ | Edge RMSE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Mean-Fill | 0.25431 | 11.89 | 0 | 0.82434 |
| TR-ALS | 0.60836 | 4.32 | 7,210 | 2.17908 |
| TR-WOPT | 0.41007 | 7.74 | 4,976 | 1.51680 |
| TT-WOPT | 0.55063 | 5.18 | 7,497 | 1.15931 |
| Adaptive-TT | 0.75916 | 2.39 | 8,504 | 1.69289 |
| TV-TT (Proposed) | 0.28028 | 11.05 | 4,967 | 0.71683 |
| **TV-TR (Proposed)** | **0.20288** | **13.86** | **212** | **0.70662** |

---

## Reproducibility & Hyperparameters

- **Random Seed**: `SEED = 42` (`CLOUD_SEED = 45`)
- **Tensor Rank**: `RANK = 4` (`TR_SWEEPS = 10`, `TR_SIGMA = 0.05`)
- **Optimization**: `Adam`, `TT_ITERATIONS = 300`, `LEARNING_RATE = 0.03`, `REG_LAMBDA = 1e-5`
- **Spatial TV Weight**: `TV_LAMBDA = 0.05` (both satellite and tree experiments)
- **Adaptive-TT**: Singular value energy threshold `ENERGY_THRESHOLD = 0.94`, `MAX_ADAPTIVE_RANK = 10`

---

## References

1. Oseledets, I. V. (2011). Tensor-train decomposition. *SIAM Journal on Scientific Computing*, 33(5), 2295–2317.
2. Zhao, Q., Zhou, G., Xie, S., Zhang, L., & Cichocki, A. (2016). Tensor ring decomposition. *arXiv preprint arXiv:1606.05535*.
3. Bengua, J. A., Phien, H. N., Tuan, H. D., & Do, M. N. (2017). Efficient tensor completion for color image and video recovery: Low-rank tensor train. *IEEE Transactions on Image Processing*, 26(5), 2466–2479.
4. Yuan, L., Li, C., Mandic, D., Cao, J., & Zhao, Q. (2019). Tensor ring decomposition with rank minimization on latent space: An efficient approach for tensor completion. *AAAI Conference on Artificial Intelligence* / *IEEE TNNLS*.
5. Rudin, L. I., Osher, S., & Fatemi, E. (1992). Nonlinear total variation based noise removal algorithms. *Physica D: Nonlinear Phenomena*, 60(1–4), 259–268.
6. Drusch, M., Del Bello, U., Carlier, S., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25–36.

---

## License

This project is licensed under the [MIT License](LICENSE). Sentinel-2 Level-2A imagery is provided by the European Space Agency (ESA) via the Copernicus Data Space Ecosystem.
