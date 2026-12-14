# Precise Angle Identification of Rotated Rectangles

**TU Dresden — Faculty of Electrical and Computer Engineering**  
Chair of Fundamentals of Electrical Engineering (Prof. Dr. phil. nat. habil. R. Tetzlaff)  
Module: *Neural Network and Memristive Hardware Accelerators (NNMHA)* — **Semester Project 12**  
Supervisor: Dr.-Ing. Carsten Knoll (`carsten.knoll@tu-dresden.de`)

---

## 1. Project Overview

This project implements and compares **classical computer-vision baselines** and **end-to-end PyTorch residual neural networks** for estimating the rotation angle $\theta \in [-10^\circ, +10^\circ]$ of synthetic greyscale rectangles with sub-degree precision — directly from full `128×128` images without hard-coded cropping:

1. **Classical OpenCV Baselines**
   - **Image Moments (Greyscale PCA):** analytical second-order central moments.
   - **`cv2.minAreaRect`:** Otsu binary thresholding + minimum-area rotated bounding box.
2. **Compact ResNet — Distribution Classification (`RectangleAngleNet`, ~193k params)**
   - Partitions $[-10^\circ, +10^\circ]$ into $K = 20$ bins ($1.0^\circ$ bin width), trained with **Gaussian soft targets** ($\sigma = 0.4^\circ$).
   - Decoded via both **Argmax bin center** and **Softmax expected value**.
3. **Compact ResNet — Continuous Regression (`RectangleAngleNet`, ~192k params)**
   - Identical CNN backbone with a 1D scalar output head, trained on normalized angles ($\theta / 10$) with MSE loss.
4. **Multi-Seed Stability & Sensor Robustness Suite**
   - 3-seed reproducibility check (`seeds = 42, 123, 7`) on clean models.
   - Corruption-augmented **Robust** variants evaluated against classical methods under **Gaussian Noise, Blur, Noise + Blur, and Low Contrast**.

---

## 2. Project Directory Structure

```text
Rotated rectangles/
├── README.md                                  # Project guide, math, instructions & final results
├── requirements.txt                           # Python dependencies
├── run_all.py                                 # One-command full reproducible pipeline
├── src/                                       # Modular, well-documented source code
│   ├── __init__.py
│   ├── generate_data.py                       # Moment-preserving bilinear affine rectangle generator
│   ├── classical_baseline.py                  # OpenCV Image Moments (PCA) & cv2.minAreaRect
│   ├── dataset.py                             # In-memory Dataset, exact geometry augs & corruptions
│   ├── models.py                              # Compact ResNet + Dual Global Pooling (~193k params)
│   ├── train.py                               # Unified trainer (soft-target cls / normalized MSE reg)
│   └── evaluate.py                            # Clean, multi-seed & robustness evaluation + plotting
├── tests/
│   └── test_sanity.py                         # Automated geometry, augmentation & model sanity tests
├── data/
│   └── raw/
│       ├── train/                             # 1,600 synthetic 128x128 PNGs
│       ├── val/                               # 200 synthetic PNGs (model selection only)
│       ├── test/                              # 200 held-out test PNGs (evaluated once)
│       └── metadata.csv                       # Ground-truth (x, y, width, height, angle_deg)
├── models/                                    # Best validation checkpoints (.pt)
│   ├── classifier_seed42.pt                   # Clean Classifier (seeds 42, 123, 7)
│   ├── classifier_seed123.pt
│   ├── classifier_seed7.pt
│   ├── regressor_seed42.pt                    # Clean Regressor (seeds 42, 123, 7)
│   ├── regressor_seed123.pt
│   ├── regressor_seed7.pt
│   ├── classifier_robust.pt                   # Corruption-augmented Classifier
│   └── regressor_robust.pt                    # Corruption-augmented Regressor
└── results/
    ├── tables/                                # All quantitative CSV benchmarks
    │   ├── evaluation_summary.csv             # Clean test split comparison (all methods)
    │   ├── multi_seed_summary.csv             # 3-seed mean +/- std stability table
    │   └── robustness_summary.csv             # Sensor corruption stress-test table
    └── figures/                               # All publication-ready plots
        ├── sample_grid.png                    # 3x3 preview of generated rectangles
        ├── classical_baseline_errors.png      # Classical baseline residual scatter
        ├── training_curves_*.png              # Train/Val loss & MAE curves per run
        ├── comparison_pred_vs_true.png        # Predicted vs. True across all methods
        ├── comparison_residuals.png           # Residual error distribution across [-10°, +10°]
        ├── comparison_error_summary.png       # MAE/RMSE bar chart & error histograms
        ├── worst_case_failures.png            # Worst-case NN test predictions visualized
        └── robustness_comparison.png          # Classical vs. NN MAE under sensor corruptions
```

---

## 3. Quick Start & Reproduction Instructions

### Step 0: Environment Setup
Create and activate an isolated Python virtual environment in the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Hardware Acceleration:** `src/train.py` and `src/evaluate.py` automatically select Apple Silicon (`mps`) if available, otherwise NVIDIA (`cuda`), falling back to `cpu`.

### Option A: Run Everything in One Command
```bash
python run_all.py
```

### Option B: Run Step by Step
1. **Generate the sub-pixel accurate synthetic dataset (1,600 train / 200 val / 200 test):**
   ```bash
   python src/generate_data.py --train-count 1600 --val-count 200 --test-count 200 --seed 42
   ```
2. **Evaluate the classical OpenCV baselines:**
   ```bash
   python src/classical_baseline.py
   ```
3. **Train the clean Neural Network Classifier & Regressor (across 3 seeds):**
   ```bash
   python -m src.train --mode classification --epochs 80 --seed 42
   python -m src.train --mode regression     --epochs 80 --seed 42
   # Optional extra seeds for stability table:
   python -m src.train --mode classification --epochs 80 --seed 123
   python -m src.train --mode regression     --epochs 80 --seed 123
   python -m src.train --mode classification --epochs 80 --seed 7
   python -m src.train --mode regression     --epochs 80 --seed 7
   ```
4. **Train the corruption-augmented Robust models:**
   ```bash
   python -m src.train --mode classification --epochs 80 --seed 42 --augment-corruptions
   python -m src.train --mode regression     --epochs 80 --seed 42 --augment-corruptions
   ```
5. **Run the full held-out test, multi-seed, and robustness evaluation suite:**
   ```bash
   python -m src.evaluate --seeds 42 123 7
   ```
6. **Run the automated sanity & invariance tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 4. Methodology & Mathematical Formulations

### 4.1 Moment-Preserving Synthetic Data Generation (`src/generate_data.py`)
Each rectangle ($w \in [40, 76]$, $h \in [14, 28]$, $w > h$ enforced to avoid $90^\circ$ symmetry ambiguity) is drawn axis-aligned on a floating-point `128×128` canvas and rotated around its exact geometric center using `cv2.warpAffine(..., flags=cv2.INTER_LINEAR)`. Because bilinear resampling acts as an isotropic separable tent filter, it preserves second-order central moment orientation to $< 0.002^\circ$ while producing smooth anti-aliased edge gradients. Centers are constrained by the rotated bounding-box half-extents plus an `8 px` margin so corners never clip outside the canvas.

### 4.2 Exact Label-Preserving Data Augmentation (`src/dataset.py`)
During training, three mathematically exact transformations (zero interpolation blur) expand effective training diversity:
- **$180^\circ$ rotation:** $\theta \to \theta$ (rectangles are $180^\circ$-symmetric).
- **Horizontal flip:** $\theta \to -\theta$.
- **Integer pixel shift** $(\Delta x, \Delta y) \in [-4, +4]^2$: $\theta \to \theta$.

### 4.3 Compact Residual Architecture (`src/models.py`)
Inspired by He et al. (2016), `RectangleAngleNet` (~192k–193k parameters) combines:
- **Strided $3\times 3$ Stem & 4 Residual Stages:** `1 -> 16 -> 24 -> 48 -> 64 -> 64`, avoiding aggressive max-pooling to preserve sub-pixel edge slopes.
- **Dual Global Pooling (`AdaptiveAvgPool2d` + `AdaptiveMaxPool2d`):** Strictly translation-invariant over the full `128×128` canvas while capturing both mean orientation features and peak edge responses.
- **Swappable MLP Head:** `Linear(128, 64) -> ReLU -> Linear(64, out_dim)`.

### 4.4 Gaussian Soft-Target Classification & Expected-Value Decoding (`src/train.py`)
With $K = 20$ bins over $[-10^\circ, +10^\circ]$ ($\Delta\theta = 1.0^\circ$, bin centers $c_k = -10 + (k + 0.5)\Delta\theta$):
- **Training Target:** A Gaussian $\mathcal{N}(\theta, \sigma^2)$ ($\sigma = 0.4^\circ$) is integrated analytically over each bin via $\operatorname{erf}(\cdot)$ and trained with soft Cross-Entropy, teaching the network ordinal angle continuity across bin boundaries.
- **Argmax Decoding:** $\hat{\theta}_{\text{bin}} = c_{\arg\max_k z_k}$ (bounded by the theoretical quantization floor $\Delta\theta / 4 = 0.25^\circ$).
- **Softmax Expected Value:** $\hat{\theta}_{\text{exp}} = \sum_{k=0}^{K-1} \operatorname{softmax}(z)_k \, c_k$ (breaks well below the $0.25^\circ$ quantization floor). Because the outermost bin centers sit at $\pm 9.5^\circ$, $\hat{\theta}_{\text{exp}}$ is mathematically bounded to $[-9.5^\circ, +9.5^\circ]$, which explains the $\approx 0.47^\circ$ worst-case error for test rectangles near $\pm 10^\circ$.

---

## 5. Benchmark Results (Held-Out Test Split, $N = 200$)

### 5.1 Clean Test Split Comparison (`results/tables/evaluation_summary.csv`)

| Method | MAE (deg) | RMSE (deg) | Max Err (deg) | $\le 0.1^\circ$ | $\le 0.5^\circ$ | Params | ms/img (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image Moments (Greyscale PCA)** | `0.0012` | `0.0018` | `0.0087` | `100.0%` | `100.0%` | `0` | `0.01` |
| **`cv2.minAreaRect` (Otsu Contour)** | `0.1306` | `0.2813` | `1.4662` | `78.5%` | `92.0%` | `0` | `0.05` |
| **NN Classifier Clean (Argmax, $K=20$)** | `0.2586` | `0.3046` | `0.7049` | `21.5%` | `92.0%` | `193,396` | `1.22` |
| **NN Classifier Clean (Softmax Expected)** | `0.0851` | `0.1169` | `0.5074` | `70.5%` | `99.5%` | `193,396` | `1.22` |
| **NN Regressor Clean (Normalized MSE)** | `0.1583` | `0.1973` | `0.6673` | `39.5%` | `99.5%` | `192,161` | `1.30` |
| **NN Classifier Robust (Softmax Expected)** | **`0.0701`** | **`0.1046`** | **`0.4702`** | **`81.0%`** | **`100.0%`** | `193,396` | `1.17` |
| **NN Regressor Robust (Normalized MSE)** | `0.1313` | `0.1673` | `0.5850` | `43.5%` | `98.5%` | `192,161` | `1.25` |

### 5.2 Multi-Seed Stability (`results/tables/multi_seed_summary.csv`, Seeds 42, 123, 7)

| Method (Clean-Trained, $n = 3$ seeds) | Test MAE (mean $\pm$ std) | Test RMSE (mean $\pm$ std) | Mean $\le 0.1^\circ$ |
| :--- | :---: | :---: | :---: |
| **NN Classifier (Argmax)** | `0.2529° ± 0.0040°` | `0.2950° ± 0.0068°` | `21.5%` |
| **NN Classifier (Softmax Expected)** | **`0.0660° ± 0.0144°`** | **`0.1008° ± 0.0121°`** | **`82.7%`** |
| **NN Regressor** | `0.1530° ± 0.0058°` | `0.1951° ± 0.0090°` | `41.7%` |

### 5.3 Sensor Robustness Stress Test (`results/tables/robustness_summary.csv`, MAE in degrees)

| Test Condition | Image Moments (PCA) | `cv2.minAreaRect` | NN Classifier (Clean) | NN Regressor (Clean) | **NN Classifier (Robust)** | NN Regressor (Robust) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **`0.0012°`** | `0.1306°` | `0.0851°` | `0.1583°` | `0.0701°` | `0.1313°` |
| **Gaussian Noise ($\sigma=0.08$)** | `28.7780°` | `0.1561°` | `0.6573°` | `0.9657°` | **`0.0861°`** | `0.1599°` |
| **Gaussian Blur ($\sigma=1.2$)** | **`0.0019°`** | `0.1194°` | `0.4574°` | `0.9950°` | `0.0716°` | `0.1348°` |
| **Noise + Blur** | `28.8045°` | `0.3176°` | `2.4254°` | `1.6871°` | **`0.1141°`** | `0.1778°` |
| **Low Contrast** | `44.2421°` | `0.1215°` | `2.4046°` | `4.5906°` | **`0.0759°`** | `0.1741°` |

### Key Takeaways
1. **Distribution Learning + Expected-Value Decoding Excels End-to-End:** Training with Gaussian soft targets and decoding via Softmax expected value achieves **`0.0660° ± 0.0144°`** 3-seed MAE (`0.0701°` for the robust model, `100%` of test images within `0.5°`) directly on full uncropped `128×128` images — outperforming both direct scalar regression (`0.1530°`) and `cv2.minAreaRect` (`0.1306°`).
2. **Quantization Floor of Argmax:** Discrete Argmax hits the theoretical `0.25°` bin-quantization limit (`0.2529° ± 0.0040°`), proving the value of continuous expected-value decoding.
3. **Where Neural Networks Beat Classical Geometry:** On spotless synthetic images, analytical **Image Moments** (`0.0012°`) are mathematically near-exact. Under realistic sensor noise or low contrast, raw Image Moments collapses (`28.8°–44.2°` MAE), whereas the **Robust NN Classifier** maintains **`0.07°–0.11°` MAE** across every corruption condition.

---

## 6. References

1. OpenCV-Python Tutorials: https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html
2. PyTorch Basics Tutorial: https://pytorch.org/tutorials/beginner/basics/intro.html
3. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep Residual Learning for Image Recognition,"* CVPR 2016 (arXiv:1512.03385).
