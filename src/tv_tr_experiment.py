"""
TV-TR: Spatially Regularized Tensor Ring Completion
====================================================
Extending 2D Total Variation Spatial Regularization to Tensor Ring (TV-TR)
and evaluating against TR-ALS, TR-WOPT (No TV), TT-WOPT, and TV-TT
under both 20% random missing and 30% contiguous cloud masks.
"""

import sys
from pathlib import Path
import csv
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tensor_ring import (
    load_patch, normalize_patch, run_tr_als, run_tt_wopt,
    PATCH_ROW, PATCH_COL, PATCH_SIZE, BANDS, RANK, SEED,
    REG_LAMBDA, LEARNING_RATE, TT_ITERATIONS, TR_SWEEPS, TR_SIGMA,
    MISSING_RATIO, DATA_DIR, PROJECT_ROOT
)
from future_work import (
    generate_cloud_mask, tv_loss_2d, run_tt_wopt_tv,
    compute_spatial_gradient_magnitude,
    CLOUD_COVERAGE, CLOUD_BLOB_SIGMA, CLOUD_SEED, TV_LAMBDA
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "future_work"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def count_tr_parameters(shape, rank):
    """
    Count parameters in 3D Tensor Ring:
      Core 1: shape (r, H, r) -> H * r^2
      Core 2: shape (r, W, r) -> W * r^2
      Core 3: shape (r, C, r) -> C * r^2
    """
    H, W, C = shape
    r = int(rank)
    return (H * r * r) + (W * r * r) + (C * r * r)


def run_tr_wopt(
    incomplete,
    rank=4,
    iterations=300,
    learning_rate=0.03,
    reg_lambda=1e-5,
    lambda_tv=0.0,
    seed=42
):
    """
    Tensor Ring Weighted Optimization with optional Spatial Total Variation (TV-TR).
    Contraction: X_hat = einsum('aib,bjc,cka->ijk', G1, G2, G3)
    """
    torch.manual_seed(seed)
    X_np = np.asarray(incomplete, dtype=np.float32)
    W_np = np.isfinite(X_np).astype(np.float32)
    num_obs = float(np.sum(W_np))

    X_filled = np.where(W_np > 0, X_np, 0.0)
    W = torch.tensor(W_np, dtype=torch.float32)
    X = torch.tensor(X_filled, dtype=torch.float32)

    Y = W * X
    norm_Y_sq = torch.sum(Y * Y)

    H, W_dim, C = X_np.shape
    r = rank

    # TR cores: shape (r, I_n, r)
    G1 = (torch.randn(r, H, r) * 0.15).requires_grad_(True)
    G2 = (torch.randn(r, W_dim, r) * 0.15).requires_grad_(True)
    G3 = (torch.randn(r, C, r) * 0.15).requires_grad_(True)
    cores = [G1, G2, G3]

    optimizer = torch.optim.Adam(cores, lr=learning_rate)
    history = []

    for it in range(iterations):
        optimizer.zero_grad()

        # Circular trace contraction
        X_hat = torch.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2])

        Z = W * X_hat
        f_obj = (0.5 * norm_Y_sq - torch.sum(Y * Z) + 0.5 * torch.sum(Z * Z)) / num_obs
        reg_penalty = sum(torch.mean(G ** 2) for G in cores)

        if lambda_tv > 0:
            tv_penalty = tv_loss_2d(X_hat)
            total_loss = f_obj + reg_lambda * reg_penalty + lambda_tv * tv_penalty
        else:
            total_loss = f_obj + reg_lambda * reg_penalty

        total_loss.backward()
        optimizer.step()

        obs_rmse = float(torch.sqrt(torch.clamp(2.0 * f_obj, min=0.0)).detach())
        history.append(obs_rmse)

    with torch.no_grad():
        final_est = torch.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2]).numpy()

    return final_est, history


def main():
    print("=" * 76)
    print("TV-TR: Spatially Regularized Tensor Ring Completion")
    print("Benchmarking TR-ALS, TR-WOPT (No TV), and TV-TR (Proposed)")
    print("=" * 76)

    # Load data
    raw_patch = load_patch(PATCH_ROW, PATCH_COL, PATCH_SIZE)
    norm_patch, _ = normalize_patch(raw_patch)

    # 1. 20% Random Mask
    rng = np.random.default_rng(SEED)
    valid_entries = np.flatnonzero(np.isfinite(norm_patch).ravel())
    num_hidden = int(MISSING_RATIO * len(valid_entries))
    hidden_indices = rng.choice(valid_entries, size=num_hidden, replace=False)
    rand_mask = np.zeros(norm_patch.shape, dtype=bool)
    rand_mask.ravel()[hidden_indices] = True
    rand_incomplete = norm_patch.copy()
    rand_incomplete[rand_mask] = np.nan

    # 2. 30% Contiguous Cloud Mask
    cloud_mask = generate_cloud_mask(norm_patch.shape, coverage=CLOUD_COVERAGE,
                                     blob_sigma=CLOUD_BLOB_SIGMA, seed=CLOUD_SEED)
    cloud_incomplete = norm_patch.copy()
    cloud_incomplete[cloud_mask] = np.nan

    print("\n--- [Experiment A: 30% Contiguous Cloud Mask] ---")

    # A1: TR-ALS
    print("Running TR-ALS on Cloud Mask...")
    t0 = time.perf_counter()
    tr_als_cloud, _ = run_tr_als(cloud_incomplete, rank=RANK, sweeps=TR_SWEEPS,
                                 reg_lambda=REG_LAMBDA, sigma=TR_SIGMA, seed=SEED)
    t_tr_als = time.perf_counter() - t0
    rmse_tr_als = float(np.sqrt(np.mean((tr_als_cloud[cloud_mask] - norm_patch[cloud_mask])**2)))
    mae_tr_als = float(np.mean(np.abs(tr_als_cloud[cloud_mask] - norm_patch[cloud_mask])))
    psnr_tr_als = float(20 * np.log10(1.0 / rmse_tr_als))
    unphys_tr_als = int(np.sum((tr_als_cloud[cloud_mask] < 0) | (tr_als_cloud[cloud_mask] > 1)))
    grad_tr_als = float(compute_spatial_gradient_magnitude(tr_als_cloud[:, :, 2])[cloud_mask[:, :, 0]].mean())

    # A2: TR-WOPT (No TV)
    print("Running TR-WOPT (No TV) on Cloud Mask...")
    t0 = time.perf_counter()
    tr_wopt_cloud, hist_tr_wopt = run_tr_wopt(cloud_incomplete, rank=RANK, iterations=TT_ITERATIONS,
                                              learning_rate=LEARNING_RATE, reg_lambda=REG_LAMBDA,
                                              lambda_tv=0.0, seed=SEED)
    t_tr_wopt = time.perf_counter() - t0
    rmse_tr_wopt = float(np.sqrt(np.mean((tr_wopt_cloud[cloud_mask] - norm_patch[cloud_mask])**2)))
    mae_tr_wopt = float(np.mean(np.abs(tr_wopt_cloud[cloud_mask] - norm_patch[cloud_mask])))
    psnr_tr_wopt = float(20 * np.log10(1.0 / rmse_tr_wopt))
    unphys_tr_wopt = int(np.sum((tr_wopt_cloud[cloud_mask] < 0) | (tr_wopt_cloud[cloud_mask] > 1)))
    grad_tr_wopt = float(compute_spatial_gradient_magnitude(tr_wopt_cloud[:, :, 2])[cloud_mask[:, :, 0]].mean())

    # A3: TV-TR (Proposed with Spatial TV)
    print(f"Running TV-TR (lambda_tv={TV_LAMBDA}) on Cloud Mask...")
    t0 = time.perf_counter()
    tv_tr_cloud, hist_tv_tr = run_tr_wopt(cloud_incomplete, rank=RANK, iterations=TT_ITERATIONS,
                                          learning_rate=LEARNING_RATE, reg_lambda=REG_LAMBDA,
                                          lambda_tv=TV_LAMBDA, seed=SEED)
    t_tv_tr = time.perf_counter() - t0
    rmse_tv_tr = float(np.sqrt(np.mean((tv_tr_cloud[cloud_mask] - norm_patch[cloud_mask])**2)))
    mae_tv_tr = float(np.mean(np.abs(tv_tr_cloud[cloud_mask] - norm_patch[cloud_mask])))
    psnr_tv_tr = float(20 * np.log10(1.0 / rmse_tv_tr))
    unphys_tv_tr = int(np.sum((tv_tr_cloud[cloud_mask] < 0) | (tv_tr_cloud[cloud_mask] > 1)))
    grad_tv_tr = float(compute_spatial_gradient_magnitude(tv_tr_cloud[:, :, 2])[cloud_mask[:, :, 0]].mean())

    # TT-WOPT and TV-TT reference numbers
    t0 = time.perf_counter()
    tt_wopt_cloud, _ = run_tt_wopt(cloud_incomplete, rank=RANK, iterations=TT_ITERATIONS,
                                  learning_rate=LEARNING_RATE, reg_lambda=REG_LAMBDA, seed=SEED)
    t_tt_wopt = time.perf_counter() - t0
    rmse_tt_wopt = float(np.sqrt(np.mean((tt_wopt_cloud[cloud_mask] - norm_patch[cloud_mask])**2)))
    mae_tt_wopt = float(np.mean(np.abs(tt_wopt_cloud[cloud_mask] - norm_patch[cloud_mask])))
    psnr_tt_wopt = float(20 * np.log10(1.0 / rmse_tt_wopt))
    unphys_tt_wopt = int(np.sum((tt_wopt_cloud[cloud_mask] < 0) | (tt_wopt_cloud[cloud_mask] > 1)))
    grad_tt_wopt = float(compute_spatial_gradient_magnitude(tt_wopt_cloud[:, :, 2])[cloud_mask[:, :, 0]].mean())

    t0 = time.perf_counter()
    tv_tt_cloud, _ = run_tt_wopt_tv(cloud_incomplete, rank=RANK, iterations=TT_ITERATIONS,
                                   learning_rate=LEARNING_RATE, reg_lambda=REG_LAMBDA,
                                   lambda_tv=TV_LAMBDA, seed=SEED)
    t_tv_tt = time.perf_counter() - t0
    rmse_tv_tt = float(np.sqrt(np.mean((tv_tt_cloud[cloud_mask] - norm_patch[cloud_mask])**2)))
    mae_tv_tt = float(np.mean(np.abs(tv_tt_cloud[cloud_mask] - norm_patch[cloud_mask])))
    psnr_tv_tt = float(20 * np.log10(1.0 / rmse_tv_tt))
    unphys_tv_tt = int(np.sum((tv_tt_cloud[cloud_mask] < 0) | (tv_tt_cloud[cloud_mask] > 1)))
    grad_tv_tt = float(compute_spatial_gradient_magnitude(tv_tt_cloud[:, :, 2])[cloud_mask[:, :, 0]].mean())

    print("\n" + "=" * 76)
    print("CLOUD RECOVERY SUMMARY (30% CONTIGUOUS CLOUD MASK):")
    print(f"  Method         | RMSE    | MAE     | PSNR (dB) | Unphys Px | Gradient")
    print("-" * 76)
    print(f"  TR-ALS         | {rmse_tr_als:.4f}  | {mae_tr_als:.4f}  | {psnr_tr_als:6.2f} dB | {unphys_tr_als:9d} | {grad_tr_als:.4f}")
    print(f"  TR-WOPT (No TV)| {rmse_tr_wopt:.4f}  | {mae_tr_wopt:.4f}  | {psnr_tr_wopt:6.2f} dB | {unphys_tr_wopt:9d} | {grad_tr_wopt:.4f}")
    print(f"  TV-TR (Ours)   | {rmse_tv_tr:.4f}  | {mae_tv_tr:.4f}  | {psnr_tv_tr:6.2f} dB | {unphys_tv_tr:9d} | {grad_tv_tr:.4f}")
    print(f"  TT-WOPT (No TV)| {rmse_tt_wopt:.4f}  | {mae_tt_wopt:.4f}  | {psnr_tt_wopt:6.2f} dB | {unphys_tt_wopt:9d} | {grad_tt_wopt:.4f}")
    print(f"  TV-TT (Ours)   | {rmse_tv_tt:.4f}  | {mae_tv_tt:.4f}  | {psnr_tv_tt:6.2f} dB | {unphys_tv_tt:9d} | {grad_tv_tt:.4f}")
    print("=" * 76)

    # Save CSV
    csv_path = OUTPUT_DIR / "tv_tr_cloud_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Family", "Spatial_Regularization", "RMSE", "MAE", "PSNR_dB", "Unphysical_Pixels", "Mean_Gradient", "Runtime_s"])
        writer.writerow(["TR-ALS", "Tensor Ring", "None (Tikhonov)", f"{rmse_tr_als:.5f}", f"{mae_tr_als:.5f}", f"{psnr_tr_als:.2f}", unphys_tr_als, f"{grad_tr_als:.4f}", f"{t_tr_als:.2f}"])
        writer.writerow(["TR-WOPT", "Tensor Ring", "None (L2 Core)", f"{rmse_tr_wopt:.5f}", f"{mae_tr_wopt:.5f}", f"{psnr_tr_wopt:.2f}", unphys_tr_wopt, f"{grad_tr_wopt:.4f}", f"{t_tr_wopt:.2f}"])
        writer.writerow(["TV-TR (Proposed)", "Tensor Ring", "2D Total Variation", f"{rmse_tv_tr:.5f}", f"{mae_tv_tr:.5f}", f"{psnr_tv_tr:.2f}", unphys_tv_tr, f"{grad_tv_tr:.4f}", f"{t_tv_tr:.2f}"])
        writer.writerow(["TT-WOPT", "Tensor Train", "None (L2 Core)", f"{rmse_tt_wopt:.5f}", f"{mae_tt_wopt:.5f}", f"{psnr_tt_wopt:.2f}", unphys_tt_wopt, f"{grad_tt_wopt:.4f}", f"{t_tt_wopt:.2f}"])
        writer.writerow(["TV-TT (Proposed)", "Tensor Train", "2D Total Variation", f"{rmse_tv_tt:.5f}", f"{mae_tv_tt:.5f}", f"{psnr_tv_tt:.2f}", unphys_tv_tt, f"{grad_tv_tt:.4f}", f"{t_tv_tt:.2f}"])
    print(f"Saved metrics CSV: {csv_path}")

    # --- [Experiment B: 20% Random Mask for TV-TR] ---
    print("\n--- [Experiment B: 20% Random Missing Mask] ---")
    tv_tr_rand, _ = run_tr_wopt(rand_incomplete, rank=RANK, iterations=TT_ITERATIONS,
                                learning_rate=LEARNING_RATE, reg_lambda=REG_LAMBDA,
                                lambda_tv=TV_LAMBDA, seed=SEED)
    rmse_tv_tr_rand = float(np.sqrt(np.mean((tv_tr_rand[rand_mask] - norm_patch[rand_mask])**2)))
    mae_tv_tr_rand = float(np.mean(np.abs(tv_tr_rand[rand_mask] - norm_patch[rand_mask])))
    psnr_tv_tr_rand = float(20 * np.log10(1.0 / rmse_tv_tr_rand))
    print(f"TV-TR on 20% Random Mask: RMSE={rmse_tv_tr_rand:.5f}, MAE={mae_tv_tr_rand:.5f}, PSNR={psnr_tv_tr_rand:.2f} dB")

    # Generate Comparison Figure
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), constrained_layout=True)
    band_idx = 2  # B04 Red
    cmap = "viridis"

    im0 = axes[0].imshow(norm_patch[:, :, band_idx], cmap=cmap, vmin=0, vmax=1)
    axes[0].set_title("Ground Truth\n(Sentinel-2 B04)", fontweight="bold")
    axes[0].axis("off")

    masked_show = np.ma.masked_where(cloud_mask[:, :, band_idx], norm_patch[:, :, band_idx])
    axes[1].imshow(masked_show, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title("Cloud Masked\n(30% Contiguous)", fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(np.clip(tr_als_cloud[:, :, band_idx], 0, 1), cmap=cmap, vmin=0, vmax=1)
    axes[2].set_title(f"TR-ALS (No TV)\nPSNR: {psnr_tr_als:.1f} dB ({unphys_tr_als} unphys)", fontweight="bold", color="#e74c3c")
    axes[2].axis("off")

    axes[3].imshow(np.clip(tv_tt_cloud[:, :, band_idx], 0, 1), cmap=cmap, vmin=0, vmax=1)
    axes[3].set_title(f"TV-TT (Our TT+TV)\nPSNR: {psnr_tv_tt:.2f} dB ({unphys_tv_tt} unphys)", fontweight="bold", color="#f39c12")
    axes[3].axis("off")

    axes[4].imshow(np.clip(tv_tr_cloud[:, :, band_idx], 0, 1), cmap=cmap, vmin=0, vmax=1)
    axes[4].set_title(f"TV-TR (Our TR+TV)\nPSNR: {psnr_tv_tr:.2f} dB ({unphys_tv_tr} unphys)", fontweight="bold", color="#27ae60")
    axes[4].axis("off")

    fig.colorbar(im0, ax=axes, fraction=0.015, pad=0.02)
    fig_path = OUTPUT_DIR / "tv_tr_cloud_comparison.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Comparison Figure: {fig_path}")

    # Generate Bar Chart showing TV impact on both TT and TR (Widened layout, clear separation, large fonts)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor="#ffffff")
    plt.subplots_adjust(wspace=0.36, left=0.10, right=0.96, top=0.86, bottom=0.18)
    methods = ["TT-WOPT\n(No TV)", "TV-TT\n(+TV)", "TR-WOPT\n(No TV)", "TV-TR\n(+TV)"]
    psnr_scores = [psnr_tt_wopt, psnr_tv_tt, psnr_tr_wopt, psnr_tv_tr]
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#16a085"]

    ax1.set_facecolor("#ffffff")
    bars1 = ax1.bar(methods, psnr_scores, color=colors, edgecolor="#333333", width=0.62, linewidth=0.9)
    for b, v in zip(bars1, psnr_scores):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.35, f"{v:.2f} dB",
                 ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax1.set_ylabel("PSNR (dB) [Higher is better]", fontsize=13, fontweight="bold")
    ax1.set_title("(a) Cloud-Region PSNR", fontsize=14, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5, color="#dddddd")
    ax1.set_ylim(0, 16.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=12)
    ax1.tick_params(axis="y", labelsize=12)

    unphys_scores = [unphys_tt_wopt, unphys_tv_tt, unphys_tr_wopt, unphys_tv_tr]
    ax2.set_facecolor("#ffffff")
    bars2 = ax2.bar(methods, unphys_scores, color=colors, edgecolor="#333333", width=0.62, linewidth=0.9)
    for b, v in zip(bars2, unphys_scores):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 18, f"{v}",
                 ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax2.set_ylabel("Unphysical Pixels (<0 or >1)", fontsize=13, fontweight="bold")
    ax2.set_title("(b) Unphysical Pixel Count", fontsize=14, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, color="#dddddd")
    ax2.set_ylim(0, 1180)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=12)
    ax2.tick_params(axis="y", labelsize=12)

    chart_path = OUTPUT_DIR / "spatial_regularization_generalization.png"
    fig.savefig(chart_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    paper_dir = PROJECT_ROOT / "paper_figures"
    if paper_dir.exists():
        import shutil
        shutil.copy2(chart_path, paper_dir / "spatial_regularization_generalization.png")
    plt.close(fig)
    print(f"Saved Generalization Bar Chart: {chart_path}")


if __name__ == "__main__":
    main()
