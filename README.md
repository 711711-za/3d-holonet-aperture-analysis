# 3D-HoloNet Ideal-ASM Diagnostic: Spatial Filtering & Forward-Model Sensitivity

A reproducible inference and diagnostic study built on [**zhou-wb/3D-HoloNet**](https://github.com/zhou-wb/3D-HoloNet) (*3D-HoloNet: fast, unfiltered, 3D hologram generation with camera-calibrated network learning*, Optics Letters 2025).

## Scope & Transparency Note

Because we do not have access to the physical SLM setup or the camera-calibrated forward-model weights (`forward_model_best_new.pth`), we evaluate the **official pretrained 3D-HoloNet generator** (`FlyingThings3Dg-unetasmunet-...-CNNpropCNN-...-epoch_60.pth`, green channel `λ = 524.9 nm`, `1080×1920` SLM, `880×1600` ROI, 8 depth planes spanning `0.0 → 4.9 mm` from WRP) using the repository's **ideal Angular Spectrum Method (ASM)** propagators (`prop_ideal.SerialProp`), and contrast it against the repository's classical **3D-DPAC** baseline under two spatial-filtering regimes:

1. **Unfiltered Ideal ASM (`F_aperture = 1.0`)**
2. **4f Fourier-Plane Filtered Ideal ASM (`F_aperture = 0.5`)**

All metrics use least-squares scalar gain matching on the `880×1600` ROI for All-in-Focus (AiF) PSNR/SSIM, and compute per-plane in-focus PSNR **strictly over active depth-mask pixels** (preventing black-background inflation).

---

## 1. Multi-Plane Focal Stack & All-in-Focus Reconstruction

![Focal Stack and AiF](outputs/fig1_focal_stack_and_aif.png)

## 2. Unfiltered vs. 4f-Filtered Comparison: 3D-HoloNet vs. 3D-DPAC

![Filter and Baseline Comparison](outputs/fig2_filter_and_baseline_comparison.png)

| Method | Spatial Filter (`F_aperture`) | Generation Time (s) | Peak VRAM (MB) | AiF PSNR (dB) | AiF SSIM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **3D-HoloNet** (pretrained on `CNNpropCNN`) | **1.0 (Unfiltered)** | **0.825** | **1387.9** | **17.31** | **0.2041** |
| **3D-HoloNet** (pretrained on `CNNpropCNN`) | **0.5 (4f Filtered)** | 0.825 | 1387.9 | **20.37** | **0.3651** |
| **3D-DPAC** (classical ASM baseline) | **1.0 (Unfiltered)** | 0.876 | — | 15.54 | 0.1958 |
| **3D-DPAC** (classical ASM baseline) | **0.5 (4f Filtered)** | 0.876 | — | **24.16** | **0.4901** |

---

## 3. Key Observations

1. **Unfiltered Robustness (`F_aperture = 1.0`)**: Removing the 4f Fourier filter causes classical 3D-DPAC to collapse by **-8.62 dB** (`24.16 → 15.54 dB`), overwhelmed by high-frequency double-phase carrier artifacts. Pretrained 3D-HoloNet degrades much more gracefully (**-3.06 dB**, `20.37 → 17.31 dB`, outperforming unfiltered 3D-DPAC by **+1.77 dB**), directly reflecting its unfiltered training objective and phase smoothness prior.
2. **Forward-Model Mismatch (`CNNpropCNN` → Ideal ASM)**: Under `F_aperture = 0.5`, 3D-DPAC (analytically matched to ideal ASM) reaches `24.16 dB`, whereas 3D-HoloNet (trained specifically for a camera-calibrated `CNNpropCNN` hardware forward model) reaches `20.37 dB` with fine residual high-frequency patterning visible in the zoomed crop. This quantitatively illustrates the sim-to-real / real-to-sim gap between calibrated hardware propagators and ideal ASM.

---

## 4. Reproducibility

Place [`zhou-wb/3D-HoloNet`](https://github.com/zhou-wb/3D-HoloNet) and the official pretrained checkpoint at `../代码/3D-HoloNet-main` (using PyTorch 2.x with `weights_only=False`), then run:

```bash
python run_3d_holonet_analysis.py
```

All raw metrics and per-plane masked PSNR values are saved to `outputs/metrics_summary.json` (tested on Python 3.12, PyTorch `2.11.0+cu128`, RTX 5070 Laptop 8 GB).
