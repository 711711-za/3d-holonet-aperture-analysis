#!/usr/bin/env python3
"""
3D-HoloNet (Optics Letters 2025) Ideal-ASM Multi-Plane Reconstruction Diagnostic
Built on zhou-wb/3D-HoloNet.

Experiments on the bundled RGB-D test scene (frame_0043, green channel 524.9 nm,
1080x1920 SLM, 880x1600 ROI, 8 depth planes spanning 0.0 -> 4.9 mm from WRP):
  1. Generate a 1080x1920 phase-only hologram via:
       (a) Pretrained 3D-HoloNet (trained under camera-calibrated CNNpropCNN)
       (b) Classical 3D-DPAC baseline (double-phase amplitude coding, repository impl)
  2. Reconstruct all 8 depth planes through ideal Angular Spectrum Method (ASM)
     under two spatial-filtering regimes:
       - F_aperture = 1.0 (unfiltered ideal ASM)
       - F_aperture = 0.5 (4f Fourier-plane aperture filtering)
  3. Quantify All-in-Focus (AiF) ROI PSNR/SSIM (with optimal scalar gain matching)
     and per-plane in-focus masked PSNR (computed strictly over active mask pixels),
     plus runtime and peak CUDA memory.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
HOLO_ROOT = SCRIPT_DIR.parent / "代码" / "3D-HoloNet-main"
OUT_DIR = SCRIPT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(HOLO_ROOT)]

import prop_ideal  # noqa: E402
import utils  # noqa: E402
from algorithm import double_phase  # noqa: E402
from image_loader import TargetLoader  # noqa: E402


def optimal_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Scale pred by least-squares scalar gain s = <pred, gt> / <pred, pred>."""
    if mask is not None:
        m = mask > 0.5
        p = pred[m]
        g = gt[m]
    else:
        p = pred.ravel()
        g = gt.ravel()
    denom = float(np.dot(p, p))
    s = float(np.dot(p, g) / denom) if denom > 1e-12 else 1.0
    return np.clip(pred * s, 0.0, 1.0), s


def compute_masked_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Compute PSNR strictly over pixels where mask > 0.5 (avoids black-background bias)."""
    m = mask > 0.5
    if int(m.sum()) == 0:
        return float("nan")
    mse = float(np.mean((pred[m] - gt[m]) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def run_threeD_dpac(
    imgs: torch.Tensor,
    masks: torch.Tensor,
    forward_asm_list: list[torch.nn.Module],
    backward_asm: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """Repository 3D-DPAC baseline (matches inference.py lines 115-126)."""
    masked_imgs = imgs * masks
    initial_phase = torch.zeros_like(masked_imgs, device=device)
    initial_complex = torch.polar(masked_imgs, initial_phase)
    for i in range(1, initial_complex.shape[1]):
        initial_phase[:, i] = (forward_asm_list[i](initial_complex[:, i]) * masks[:, i]).angle()
    complex_field = torch.polar(masked_imgs, initial_phase)
    for i in range(initial_complex.shape[1] - 1):
        complex_field[:, i + 1] = forward_asm_list[1](complex_field[:, i]) * (1 - masks[:, i + 1]) + complex_field[:, i + 1]
    slm_complex = backward_asm(complex_field[:, -1])
    return double_phase(slm_complex, three_pi=False, mean_adjust=True)


def evaluate_reconstruction(
    recon_amp_8: np.ndarray,
    gt_amp: np.ndarray,
    crop_masks_8: np.ndarray,
) -> dict:
    """
    recon_amp_8: (8, H_roi, W_roi)
    gt_amp:      (H_roi, W_roi) in [0, 1]
    crop_masks_8:(8, H_roi, W_roi) binary-like
    """
    # Composite All-in-Focus (AiF) image from the 8 depth slices
    aif_raw = np.sum(recon_amp_8 * crop_masks_8, axis=0)
    aif_scaled, gain = optimal_scale(aif_raw, gt_amp)

    aif_psnr = float(calc_psnr(gt_amp, aif_scaled, data_range=1.0))
    aif_ssim = float(calc_ssim(gt_amp, aif_scaled, data_range=1.0))

    # Apply the same global physical gain to each plane, then compute strictly masked PSNR
    plane_metrics = []
    for idx in range(recon_amp_8.shape[0]):
        plane_scaled = np.clip(recon_amp_8[idx] * gain, 0.0, 1.0)
        mask_frac = float((crop_masks_8[idx] > 0.5).mean())
        m_psnr = compute_masked_psnr(plane_scaled, gt_amp, crop_masks_8[idx])
        plane_metrics.append({
            "plane_idx": idx,
            "mask_area_frac": round(mask_frac, 4),
            "masked_psnr_db": round(m_psnr, 2) if not np.isnan(m_psnr) else None,
        })

    return {
        "aif_psnr_db": round(aif_psnr, 2),
        "aif_ssim": round(aif_ssim, 4),
        "optimal_gain": round(gain, 4),
        "per_plane": plane_metrics,
        "aif_img": aif_scaled,
        "planes_scaled": np.clip(recon_amp_8 * gain, 0.0, 1.0),
    }


def plot_focal_stack_and_aif(
    gt_amp: np.ndarray,
    depth_vis: np.ndarray,
    holo_phase: np.ndarray,
    eval_holo_f1: dict,
    eval_holo_f05: dict,
    eval_dpac_f05: dict,
    prop_dists_mm: list[float],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "figure.dpi": 200,
    })

    # Row 0: GT Green Amplitude | Depth Map | Generated SLM Phase | AiF (3D-HoloNet, F=0.5)
    # Row 1: 4 representative focal planes under F_aperture=1.0 (unfiltered ASM)
    # Row 2: Same 4 focal planes under F_aperture=0.5 (4f filtered ASM)
    sel_planes = [0, 2, 5, 7]
    fig, axes = plt.subplots(3, 4, figsize=(15.2, 8.8), constrained_layout=True)

    axes[0, 0].imshow(gt_amp, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Ground-Truth Amplitude (Green, ROI)", fontweight="bold")

    axes[0, 1].imshow(depth_vis, cmap="viridis")
    axes[0, 1].set_title("Input Depth Map (frame_0043)", fontweight="bold")

    phase_wrapped = ((holo_phase + np.pi) % (2 * np.pi)) / (2 * np.pi)
    axes[0, 2].imshow(phase_wrapped, cmap="twilight", vmin=0, vmax=1)
    axes[0, 2].set_title("3D-HoloNet SLM Phase (1080×1920)", fontweight="bold")

    axes[0, 3].imshow(eval_holo_f05["aif_img"], cmap="gray", vmin=0, vmax=1)
    axes[0, 3].set_title(
        f"AiF Recon (3D-HoloNet, F=0.5)\nPSNR={eval_holo_f05['aif_psnr_db']:.2f} dB | SSIM={eval_holo_f05['aif_ssim']:.3f}",
        fontweight="bold",
    )

    for col, p_idx in enumerate(sel_planes):
        z_mm = prop_dists_mm[p_idx]
        p_f1 = eval_holo_f1["per_plane"][p_idx]["masked_psnr_db"]
        p_f05 = eval_holo_f05["per_plane"][p_idx]["masked_psnr_db"]

        axes[1, col].imshow(eval_holo_f1["planes_scaled"][p_idx], cmap="gray", vmin=0, vmax=1)
        axes[1, col].set_title(f"Plane {p_idx} (Δz={z_mm:.1f} mm) | F=1.0\nIn-Focus PSNR={p_f1:.2f} dB")
        if col == 0:
            axes[1, col].set_ylabel("Unfiltered ASM\n(F_aperture = 1.0)", fontweight="bold")

        axes[2, col].imshow(eval_holo_f05["planes_scaled"][p_idx], cmap="gray", vmin=0, vmax=1)
        axes[2, col].set_title(f"Plane {p_idx} (Δz={z_mm:.1f} mm) | F=0.5\nIn-Focus PSNR={p_f05:.2f} dB")
        if col == 0:
            axes[2, col].set_ylabel("4f Filtered ASM\n(F_aperture = 0.5)", fontweight="bold")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "3D-HoloNet Pretrained Inference (λ = 524.9 nm): Ideal ASM Multi-Plane Focal Stack & 4f Spatial Filtering\n"
        f"AiF Quality — 3D-HoloNet (F=1.0): {eval_holo_f1['aif_psnr_db']:.2f} dB / SSIM {eval_holo_f1['aif_ssim']:.3f}  |  "
        f"3D-HoloNet (F=0.5): {eval_holo_f05['aif_psnr_db']:.2f} dB / SSIM {eval_holo_f05['aif_ssim']:.3f}  |  "
        f"3D-DPAC (F=0.5): {eval_dpac_f05['aif_psnr_db']:.2f} dB / SSIM {eval_dpac_f05['aif_ssim']:.3f}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_method_and_filter_comparison(
    gt_amp: np.ndarray,
    eval_map: dict[str, dict],
    prop_dists_mm: list[float],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), constrained_layout=True)

    # Select a central detailed crop (280x360) for visual inspection of ringing/speckle
    H, W = gt_amp.shape
    y0, y1 = H // 2 - 140, H // 2 + 140
    x0, x1 = W // 2 - 180, W // 2 + 180

    panels = [
        ("GT (Zoomed Crop)", gt_amp[y0:y1, x0:x1]),
        (
            f"3D-HoloNet | F=1.0 (Unfiltered)\nAiF PSNR={eval_map['holonet_f1']['aif_psnr_db']:.2f} dB, SSIM={eval_map['holonet_f1']['aif_ssim']:.3f}",
            eval_map["holonet_f1"]["aif_img"][y0:y1, x0:x1],
        ),
        (
            f"3D-HoloNet | F=0.5 (4f Filtered)\nAiF PSNR={eval_map['holonet_f05']['aif_psnr_db']:.2f} dB, SSIM={eval_map['holonet_f05']['aif_ssim']:.3f}",
            eval_map["holonet_f05"]["aif_img"][y0:y1, x0:x1],
        ),
        (
            f"3D-DPAC | F=1.0 (Unfiltered)\nAiF PSNR={eval_map['dpac_f1']['aif_psnr_db']:.2f} dB, SSIM={eval_map['dpac_f1']['aif_ssim']:.3f}",
            eval_map["dpac_f1"]["aif_img"][y0:y1, x0:x1],
        ),
        (
            f"3D-DPAC | F=0.5 (4f Filtered)\nAiF PSNR={eval_map['dpac_f05']['aif_psnr_db']:.2f} dB, SSIM={eval_map['dpac_f05']['aif_ssim']:.3f}",
            eval_map["dpac_f05"]["aif_img"][y0:y1, x0:x1],
        ),
    ]

    for idx, (title, img) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-right: Per-plane in-focus masked PSNR across all 8 depth planes
    ax_p = axes[1, 2]
    xs = np.array(prop_dists_mm)
    styles = [
        ("holonet_f1", "3D-HoloNet (F=1.0)", "#d62728", "o-"),
        ("holonet_f05", "3D-HoloNet (F=0.5)", "#ff7f0e", "s--"),
        ("dpac_f1", "3D-DPAC (F=1.0)", "#1f77b4", "^-."),
        ("dpac_f05", "3D-DPAC (F=0.5)", "#2ca02c", "d:"),
    ]
    for key, label, color, fmt in styles:
        ys = [p["masked_psnr_db"] for p in eval_map[key]["per_plane"]]
        ax_p.plot(xs, ys, fmt, color=color, lw=1.9, ms=5.5, label=label)
    ax_p.set_title("Per-Plane In-Focus Masked PSNR vs. Depth", fontweight="bold")
    ax_p.set_xlabel("Plane Offset from WRP Δz (mm)")
    ax_p.set_ylabel("In-Focus Masked PSNR (dB)")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="best", frameon=True)

    fig.suptitle(
        "Forward-Model & Spatial-Filtering Sensitivity: Pretrained 3D-HoloNet vs. 3D-DPAC under Ideal ASM\n"
        "(3D-HoloNet checkpoint was trained with camera-calibrated CNNpropCNN; evaluated here with ideal ASM)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.chdir(HOLO_ROOT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Exact optical configuration from inference.py
    prop_dist = 0.10
    backward_prop_dist = -0.1049
    prop_dists_from_wrp = [0.0000, 0.0007, 0.0014, 0.0021, 0.0028, 0.0035, 0.0042, 0.0049]
    virtual_depth_planes = [
        0.0,
        0.08417508417508479,
        0.14124293785310726,
        0.24299599771297942,
        0.3171856978085348,
        0.4155730533683304,
        0.5319148936170226,
        0.6112104949314254,
    ]
    channel = 1  # green
    wavelength = [6.379e-07, 5.249e-07, 4.435e-07][channel]
    feature_size = (8.0e-06, 8.0e-06)
    image_res = (1080, 1920)
    roi_res = (880, 1600)

    ckpt_path = HOLO_ROOT / "FlyingThings3Dg-unetasmunet-0.0001-CNNpropCNN-1080_1920-880_1600-8_target_planes-in-focus-loss_epoch_60.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dataset = TargetLoader(
        data_path=str(HOLO_ROOT / "data"),
        target_type="rgbd",
        channel=channel,
        image_res=image_res,
        roi_res=roi_res,
        virtual_depth_planes=virtual_depth_planes,
    )
    loader = DataLoader(dataset, batch_size=1)
    imgs, masks, depth, imgs_id = next(iter(loader))
    imgs = imgs.to(device)
    masks = masks.to(device)

    crop_masks = utils.crop_image(masks, roi_res, stacked_complex=False)
    crop_gt = utils.crop_image(imgs, roi_res, stacked_complex=False)
    gt_amp_np = crop_gt.squeeze().detach().cpu().numpy().astype(np.float64)
    crop_masks_np = crop_masks.squeeze(0).detach().cpu().numpy().astype(np.float64)
    depth_np = utils.crop_image(depth, roi_res, stacked_complex=False).squeeze().detach().cpu().numpy().astype(np.float64)

    # Ideal ASM propagators (F_aperture = 1.0 and 0.5)
    prop_f1 = prop_ideal.SerialProp(
        prop_dist, wavelength, feature_size, "ASM", F_aperture=1.0, prop_dists_from_wrp=prop_dists_from_wrp, dim=1
    ).to(device)
    prop_f05 = prop_ideal.SerialProp(
        prop_dist, wavelength, feature_size, "ASM", F_aperture=0.5, prop_dists_from_wrp=prop_dists_from_wrp, dim=1
    ).to(device)

    forward_asm_list = [
        prop_ideal.SerialProp(d, wavelength, feature_size, "ASM", F_aperture=1.0, dim=1).to(device)
        for d in prop_dists_from_wrp
    ]
    backward_asm = prop_ideal.SerialProp(backward_prop_dist, wavelength, feature_size, "ASM", F_aperture=1.0, dim=1).to(device)

    # 1. Pretrained 3D-HoloNet inference
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        model = torch.load(str(ckpt_path), map_location=device, weights_only=False).to(device)
        model.eval()
        masked_imgs = imgs * masks
        holonet_phase = model(masked_imgs)
        if isinstance(holonet_phase, tuple):
            holonet_phase = holonet_phase[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    holonet_infer_s = time.perf_counter() - t0
    holonet_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Reconstruct 3D-HoloNet under F=1.0 and F=0.5
    with torch.no_grad():
        recon_holo_f1 = utils.crop_image(prop_f1(holonet_phase).abs(), roi_res, stacked_complex=False)
        recon_holo_f05 = utils.crop_image(prop_f05(holonet_phase).abs(), roi_res, stacked_complex=False)

    # 2. Classical 3D-DPAC baseline
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        dpac_phase = run_threeD_dpac(imgs, masks, forward_asm_list, backward_asm, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dpac_s = time.perf_counter() - t1

    with torch.no_grad():
        recon_dpac_f1 = utils.crop_image(prop_f1(dpac_phase).abs(), roi_res, stacked_complex=False)
        recon_dpac_f05 = utils.crop_image(prop_f05(dpac_phase).abs(), roi_res, stacked_complex=False)

    eval_map = {
        "holonet_f1": evaluate_reconstruction(recon_holo_f1.squeeze(0).cpu().numpy().astype(np.float64), gt_amp_np, crop_masks_np),
        "holonet_f05": evaluate_reconstruction(recon_holo_f05.squeeze(0).cpu().numpy().astype(np.float64), gt_amp_np, crop_masks_np),
        "dpac_f1": evaluate_reconstruction(recon_dpac_f1.squeeze(0).cpu().numpy().astype(np.float64), gt_amp_np, crop_masks_np),
        "dpac_f05": evaluate_reconstruction(recon_dpac_f05.squeeze(0).cpu().numpy().astype(np.float64), gt_amp_np, crop_masks_np),
    }

    print(f"Scene: {imgs_id[0]} | Device: {device}")
    print(f"3D-HoloNet inference: {holonet_infer_s:.3f}s | Peak VRAM: {holonet_peak_mb:.1f} MB")
    print(f"3D-DPAC baseline    : {dpac_s:.3f}s")
    for k, ev in eval_map.items():
        print(f"  {k:12s} | AiF PSNR = {ev['aif_psnr_db']:.2f} dB | AiF SSIM = {ev['aif_ssim']:.4f} | gain = {ev['optimal_gain']:.4f}")

    prop_dists_mm = [d * 1e3 for d in prop_dists_from_wrp]
    holo_phase_np = holonet_phase.squeeze().detach().cpu().numpy().astype(np.float64)

    fig1_path = OUT_DIR / "fig1_focal_stack_and_aif.png"
    fig2_path = OUT_DIR / "fig2_filter_and_baseline_comparison.png"
    plot_focal_stack_and_aif(
        gt_amp_np, depth_np, holo_phase_np,
        eval_map["holonet_f1"], eval_map["holonet_f05"], eval_map["dpac_f05"],
        prop_dists_mm, fig1_path,
    )
    plot_method_and_filter_comparison(gt_amp_np, eval_map, prop_dists_mm, fig2_path)

    summary = {
        "scene_id": imgs_id[0],
        "device": str(device),
        "wavelength_nm": round(wavelength * 1e9, 1),
        "slm_resolution": list(image_res),
        "roi_resolution": list(roi_res),
        "prop_dist_m": prop_dist,
        "prop_dists_from_wrp_mm": prop_dists_mm,
        "checkpoint": ckpt_path.name,
        "holonet_inference_s": round(holonet_infer_s, 3),
        "holonet_peak_vram_mb": round(holonet_peak_mb, 1),
        "dpac_runtime_s": round(dpac_s, 3),
        "results": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("aif_img", "planes_scaled")}
            for k, v in eval_map.items()
        },
    }
    (OUT_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved 2 figures and metrics_summary.json to: {OUT_DIR}")


if __name__ == "__main__":
    main()
