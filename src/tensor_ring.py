"""
Satellite Image Recovery Using Low-Rank Tensor Decomposition
============================================================
Sentinel-2 multispectral recovery pipeline using:
  1. Mean-fill baseline
  2. Tensor Ring completion via regularized TR-ALS (matching Slide 3.2: SVD + N(0,sigma) Init & ALS)
  3. Tensor Train completion via Weighted Optimization (matching Algorithm 1: TT-WOPT)

Authors / Context:
  Research project evaluating multilinear tensor completion on Sentinel-2
  multispectral imagery (B02: Blue, B03: Green, B04: Red, B08: Near-Infrared).
"""

from pathlib import Path
import csv
import time
import sys

import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
import torch


# ============================================================
# CONFIGURATION & HYPERPARAMETERS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ["B02.tif", "B03.tif", "B04.tif", "B08.tif"]

# Spatial patch settings:
# Sentinel-2 scenes (10980x10980) often have black margin borders (zeros).
# PATCH_ROW and PATCH_COL specify the top-left offset of the region of interest.
PATCH_SIZE = 64
PATCH_ROW = 9000
PATCH_COL = 7000

# Experiment parameters
MISSING_RATIO = 0.20   # 20% random missing entries
RANK = 4               # Tensor rank R for TR (R_0 = R_N = R) and TT
TR_SWEEPS = 10         # Alternating least squares sweeps for TR-ALS
TR_SIGMA = 0.05        # Standard deviation sigma for N(0, sigma) in TR SVD initialization
TT_ITERATIONS = 300    # Optimization iterations for TT-WOPT
LEARNING_RATE = 0.03   # Learning rate for optimizer in TT-WOPT
REG_LAMBDA = 1e-5      # Regularization factor lambda
SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 1. LOAD AND VERIFY SENTINEL-2 TIFF BANDS
# ============================================================

def _resolve_band_path(filename):
    """Locate a Sentinel-2 band GeoTIFF in dataset/, patches/, or project root."""
    candidates = [
        DATA_DIR / filename,
        DATA_DIR / "patches" / filename,
        PROJECT_ROOT / filename,
        PROJECT_ROOT / "patches" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Missing TIFF file: {filename}\n"
        f"Please ensure {filename} is located in {DATA_DIR} or {PROJECT_ROOT}."
    )


def verify_and_get_metadata():
    """
    Check that all four band files exist, are compatible in shape, CRS,
    transform, and resolution, and return metadata with the reference profile.
    """
    profiles = []
    metadata = []

    for filename in BANDS:
        path = _resolve_band_path(filename)

        with rasterio.open(path) as src:
            profiles.append(src.profile.copy())
            metadata.append((src.width, src.height, src.crs, src.transform))

    reference = metadata[0]
    for filename, current in zip(BANDS, metadata):
        if (
            current[0] != reference[0]
            or current[1] != reference[1]
            or current[2] != reference[2]
            or not current[3].almost_equals(reference[3])
        ):
            raise ValueError(
                f"File {filename} is not spatially aligned with {BANDS[0]}.\n"
                f"Reference (W,H,CRS,Transform): {reference}\n"
                f"Current   (W,H,CRS,Transform): {current}"
            )

    return profiles[0]


def find_valid_patch(patch_size=64, band_file="B04.tif"):
    """
    Automatically search for an interior spatial patch with rich variance
    and no missing/zero border pixels.
    """
    path = _resolve_band_path(band_file)
    with rasterio.open(path) as src:
        h, w = src.shape
        best_std = -1.0
        best_loc = (h // 2, w // 2)

        for r in range(1000, h - 1000 - patch_size, 500):
            for c in range(1000, w - 1000 - patch_size, 500):
                win = Window(c, r, patch_size, patch_size)
                data = src.read(1, window=win).astype(np.float32)
                if np.any(data == 0):
                    continue
                std = float(data.std())
                if std > best_std:
                    best_std = std
                    best_loc = (r, c)

    return best_loc


def load_patch(row, col, size):
    """
    Load a spatial window across all four bands without loading the entire
    multi-gigabyte scene into RAM. Supports both full scenes and extracted patches.
    """
    arrays = []

    for filename in BANDS:
        path = _resolve_band_path(filename)
        with rasterio.open(path) as src:
            # If the raster is a cropped patch smaller than offset (e.g. 500x500), take center crop
            r = row if (row + size <= src.height) else (src.height - size) // 2
            c = col if (col + size <= src.width) else (src.width - size) // 2
            window = Window(c, r, size, size)
            data = src.read(1, window=window).astype(np.float32)
            data[data == 0] = np.nan
            data[~np.isfinite(data)] = np.nan
            arrays.append(data)

    patch = np.stack(arrays, axis=-1)
    return patch


# ============================================================
# 2. CONTRAST NORMALIZATION & CALIBRATION
# ============================================================

def normalize_patch(patch):
    """
    Normalize each band to [0, 1] using robust 2% - 98% percentile stretching.
    """
    normalized = np.full_like(patch, np.nan, dtype=np.float32)
    bounds = []

    for b in range(patch.shape[2]):
        plane = patch[:, :, b]
        valid = np.isfinite(plane)

        if not valid.any():
            raise ValueError(f"Band {BANDS[b]} contains no valid data in the selected patch.")

        low, high = np.percentile(plane[valid], [2, 98])
        if high <= low:
            high = low + 1.0

        normalized[:, :, b][valid] = np.clip(
            (plane[valid] - low) / (high - low), 0.0, 1.0
        )
        bounds.append((float(low), float(high)))

    return normalized, bounds


# ============================================================
# 3. BASELINE: BAND-WISE MEAN IMPUTATION
# ============================================================

def mean_fill(incomplete):
    """
    Simple baseline: fills each missing pixel with the observed mean
    of that respective spectral band.
    """
    result = incomplete.copy()
    for b in range(incomplete.shape[2]):
        plane = incomplete[:, :, b]
        valid = np.isfinite(plane)
        if not valid.any():
            raise ValueError(f"Band {BANDS[b]} has no observed values to compute mean.")
        mean_val = float(np.mean(plane[valid]))
        result[:, :, b][~valid] = mean_val
    return result


# ============================================================
# 4. TENSOR RING COMPLETION VIA TR-ALS (MATCHING SLIDE 3.2)
# ============================================================

def initialize_tr_svd(X_obs, rank, sigma=0.05, seed=42):
    """
    Algorithm: TR-ALS Core Initialization via Sequential SVD + N(0, sigma)
    Matches Slide 3.2 (Right Box, Steps 1 to 10):
      Step 1: Mode-1 canonical matricization X_1 = X_(1) in R^{I_1 x (I_2 * I_3)}.
      Step 2: Apply SVD: X_1 = U_1 * S_1 * V_1^T, threshold singular values to T_1,
              reshape U_1 and extend to R^{R x I_1 x R} by filling with N(0, sigma).
      Step 3: Let M_1 = S_1 * V_1^T.
      Steps 4-8: For l = 2 to N-1, reshape M_{l-1}, apply SVD, extend U_l to
                 R^{R x I_l x R} with N(0, sigma), and set M_l = S_l * V_l^T.
      Step 9: Reshape M_{N-1} and extend to U_N in R^{R x I_N x R} with N(0, sigma).
      Step 10: Return core tensors U^{(1)}, ..., U^{(N)}.
    """
    rng = np.random.default_rng(seed)
    I1, I2, I3 = X_obs.shape
    R = rank

    # Step 1: Mode-1 canonical matricization X_1 in R^{I_1 x (I_2 * I_3)}
    X1 = X_obs.reshape(I1, I2 * I3)

    # Step 2: SVD on X_1 and extend U_1 with N(0, sigma)
    U1_svd, S1_svd, Vt1_svd = np.linalg.svd(X1, full_matrices=False)
    T1 = min(R, U1_svd.shape[1])
    U1 = rng.normal(0.0, sigma, size=(R, I1, R))
    U1[0, :, :T1] = U1_svd[:, :T1]

    # Step 3: M_1 = S_1 * V_1^T, extended to R x (I_2 * I_3)
    M1_sub = np.diag(S1_svd[:T1]) @ Vt1_svd[:T1, :]
    M1 = rng.normal(0.0, sigma, size=(R, I2 * I3))
    M1[:T1, :] = M1_sub

    # Steps 4-8 (l = 2): Reshape M_1 to X_2 in R^{(R * I_2) x I_3}, compute SVD
    X2 = M1.reshape(R * I2, I3)
    U2_svd, S2_svd, Vt2_svd = np.linalg.svd(X2, full_matrices=False)
    T2 = min(R, U2_svd.shape[1])
    U2 = rng.normal(0.0, sigma, size=(R, I2, R))
    U2[:, :, :T2] = U2_svd[:, :T2].reshape(R, I2, T2)

    # Step 7: M_2 = S_2 * V_2^T
    M2_sub = np.diag(S2_svd[:T2]) @ Vt2_svd[:T2, :]

    # Step 9: Reshape M_2 and extend to U_3 in R^{R x I_3 x R} with N(0, sigma)
    U3 = rng.normal(0.0, sigma, size=(R, I3, R))
    U3[:T2, :, 0] = M2_sub

    # Step 10: Return initialized TR cores U^{(1)}, U^{(2)}, U^{(3)}
    return [U1, U2, U3]


def run_tr_als(incomplete, rank=4, sweeps=10, reg_lambda=1e-5, sigma=0.05, seed=42):
    """
    Tensor Ring Alternating Least Squares (TR-ALS) matching Slide 3.2:
      1. Circular Trace Factorization:
         X(i_1, i_2, i_3) = Trace( U^{(1)}(i_1) * U^{(2)}(i_2) * U^{(3)}(i_3) )
         where U^{(n)} in R^{R_{n-1} x I_n x R_n} with periodic boundary R_0 = R_N = R.
      2. Core Initialization via SVD + N(0, sigma) (Steps 1-10).
      3. Regularized Alternating Least Squares (TR-ALS) & System Inversion per Mode Slice:
         For each observed entry q, design vector D_{(q,:)} = vec((B * A^T)^T),
         solved via regularized normal equations (equivalent to [D; sqrt(lambda)I] \\ [target; 0]).
    """
    X = np.asarray(incomplete, dtype=np.float64)
    observed = np.isfinite(X)
    obs_indices = np.argwhere(observed)
    obs_values = X[observed]

    if len(obs_values) == 0:
        raise ValueError("No observed entries provided to TR-ALS.")

    order = X.ndim
    # Initialize missing entries with 0 for the initial SVD step
    X_zero_filled = np.where(observed, X, 0.0)
    cores = initialize_tr_svd(X_zero_filled, rank=rank, sigma=sigma, seed=seed)

    history = []

    for sweep in range(sweeps):
        for mode in range(order):
            m1 = (mode + 1) % order
            m2 = (mode + 2) % order

            # Contract the other two cores along the ring:
            # For each observed entry q, D_{(q,:)} = vec((U^{(m1)}(j) * U^{(m2)}(k))^T)
            all_env_T = np.einsum('bjc,cka->jkab', cores[m1], cores[m2])

            dim_m = cores[mode].shape[1]
            r_left = cores[mode].shape[0]
            r_right = cores[mode].shape[2]
            param_dim = r_left * r_right

            for slice_idx in range(dim_m):
                sel = obs_indices[obs_indices[:, mode] == slice_idx]
                if len(sel) == 0:
                    continue

                idx_m1 = sel[:, m1]
                idx_m2 = sel[:, m2]

                design = all_env_T[idx_m1, idx_m2].reshape(len(sel), param_dim)
                target = X[tuple(sel.T)]

                # System inversion per mode slice with Tikhonov regularization lambda
                gram = design.T @ design + reg_lambda * np.eye(param_dim)
                rhs = design.T @ target

                try:
                    sol = np.linalg.solve(gram, rhs)
                except np.linalg.LinAlgError:
                    sol = np.linalg.lstsq(gram, rhs, rcond=None)[0]

                cores[mode][:, slice_idx, :] = sol.reshape(r_left, r_right)

        # Reconstruct full tensor via circular trace: Trace(U^{(1)} * U^{(2)} * U^{(3)})
        estimate = np.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2])
        obs_rmse = np.sqrt(np.mean((estimate[observed] - obs_values) ** 2))
        history.append(float(obs_rmse))
        print(f"  [TR-ALS] Sweep {sweep+1:2d}/{sweeps:2d} - Observed RMSE: {obs_rmse:.6f}")

    final_recon = np.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2])
    return final_recon, history


# ============================================================
# 5. TENSOR TRAIN WEIGHTED OPTIMIZATION (MATCHING ALGORITHM 1: TT-WOPT)
# ============================================================

def run_tt_wopt(
    incomplete,
    rank=4,
    iterations=300,
    learning_rate=0.03,
    reg_lambda=1e-5,
    seed=42
):
    """
    Algorithm 1: Tensor-train Weighted Optimization (TT-WOPT)
    Matches the uploaded slide step-by-step:
      Input: N-way incomplete tensor X and binary observation weight tensor W.
      Initialization: core tensors G^{(1)}, G^{(2)}, ..., G^{(N)} of tensor X.
      1. Compute Y = W * X.
      For each optimization iteration:
        2. Compute Z = W * << G^{(1)}, G^{(2)}, ..., G^{(N)} >>.
        3. Compute objective function:
             f = 1/2 ||Y||^2 - <Y, Z> + 1/2 ||Z||^2  (equivalent to 1/2 ||Z - Y||_F^2)
        4. Compute partial derivatives df / dG^{(n)}_{(2)} = (Z_{(n)} - Y_{(n)}) (G^{(-n)})^T.
        5. Use optimization algorithm (Adam) to update G^{(1)}, G^{(2)}, ..., G^{(N)}.
      Until optimization stopping condition is reached.
      Return core tensors G^{(1)}, G^{(2)}, ..., G^{(N)}.
    """
    torch.manual_seed(seed)
    X_np = np.asarray(incomplete, dtype=np.float32)
    W_np = np.isfinite(X_np).astype(np.float32)  # Weight tensor W (1 if observed, 0 if missing)
    num_obs = float(np.sum(W_np))

    # Input tensors X and W
    X_filled = np.where(W_np > 0, X_np, 0.0)
    W = torch.tensor(W_np, dtype=torch.float32)
    X = torch.tensor(X_filled, dtype=torch.float32)

    # Step 1: Compute Y = W * X
    Y = W * X
    norm_Y_sq = torch.sum(Y * Y)

    # Initialization: Core tensors G^{(1)}, G^{(2)}, G^{(3)} with TT boundary ranks R_0 = R_3 = 1
    shape = X_np.shape
    G1 = (torch.randn(1, shape[0], rank) * 0.15).requires_grad_()
    G2 = (torch.randn(rank, shape[1], rank) * 0.15).requires_grad_()
    G3 = (torch.randn(rank, shape[2], 1) * 0.15).requires_grad_()
    cores = [G1, G2, G3]

    optimizer = torch.optim.Adam(cores, lr=learning_rate)
    history = []

    for it in range(iterations):
        optimizer.zero_grad()

        # Contract << G^{(1)}, G^{(2)}, G^{(3)} >>
        t12 = torch.tensordot(cores[0], cores[1], dims=([-1], [0]))
        X_hat = torch.tensordot(t12, cores[2], dims=([-1], [0])).squeeze(0).squeeze(-1)

        # Step 2: Compute Z = W * << G^{(1)}, G^{(2)}, ..., G^{(N)} >>
        Z = W * X_hat

        # Step 3: Compute objective function f = 1/2 ||Y||^2 - <Y, Z> + 1/2 ||Z||^2
        # (Normalized by num_obs for consistent learning rate scaling)
        f_obj = (0.5 * norm_Y_sq - torch.sum(Y * Z) + 0.5 * torch.sum(Z * Z)) / num_obs
        reg_penalty = sum(torch.mean(G ** 2) for G in cores)
        total_loss = f_obj + reg_lambda * reg_penalty

        # Step 4: Compute all partial derivatives df / dG^{(n)}
        total_loss.backward()

        # Step 5: Use optimization algorithm to update G^{(1)}, G^{(2)}, ..., G^{(N)}
        optimizer.step()

        # Since f_obj = 1/(2 * |Omega|) * ||Z - Y||_F^2, observed RMSE = sqrt(2 * f_obj)
        obs_rmse = float(torch.sqrt(torch.clamp(2.0 * f_obj, min=0.0)).detach())
        history.append(obs_rmse)

        if (it + 1) % 50 == 0 or it == iterations - 1:
            print(f"  [TT-WOPT] Iteration {it+1:3d}/{iterations:3d} - Observed RMSE: {obs_rmse:.6f}")

    with torch.no_grad():
        t12 = torch.tensordot(cores[0], cores[1], dims=([-1], [0]))
        final_est = torch.tensordot(t12, cores[2], dims=([-1], [0])).squeeze(0).squeeze(-1).numpy()

    return final_est, history


# ============================================================
# 6. EVALUATION METRICS (STRICTLY ON HIDDEN ENTRIES)
# ============================================================

def evaluate_recovery(ground_truth, prediction, test_mask):
    """
    Evaluate RMSE, MAE, and PSNR strictly on artificially hidden test entries.
    Observed entries are NEVER included in these metrics.
    """
    truth = ground_truth[test_mask]
    pred = prediction[test_mask]

    diff = pred - truth
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    if rmse > 0:
        psnr = float(20.0 * np.log10(1.0 / rmse))
    else:
        psnr = float("inf")

    return {
        "RMSE": rmse,
        "MAE": mae,
        "PSNR_dB": psnr,
        "Test_entries": int(len(truth))
    }


# ============================================================
# 7. SCIENTIFIC VISUALIZATION
# ============================================================

def plot_method_grid(original, incomplete, reconstruction, method_name, filename):
    """
    Generate a 4-row x 3-column scientific figure:
      Row 1: B02 Blue, Row 2: B03 Green, Row 3: B04 Red, Row 4: B08 NIR
      Col 1: Original, Col 2: Masked (white missing pixels), Col 3: Reconstructed
    """
    band_titles = ["B02 (Blue)", "B03 (Green)", "B04 (Red)", "B08 (NIR)"]
    fig, axes = plt.subplots(4, 3, figsize=(11, 13), constrained_layout=True)
    fig.suptitle(f"Sentinel-2 Image Recovery: {method_name}", fontsize=14, fontweight="bold")

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    for b in range(4):
        masked_plane = np.ma.masked_invalid(incomplete[:, :, b])

        panels = [
            (original[:, :, b], f"Original {band_titles[b]}"),
            (masked_plane, f"Masked (20% missing) {band_titles[b]}"),
            (reconstruction[:, :, b], f"{method_name} {band_titles[b]}")
        ]

        for col_idx, (img_data, title) in enumerate(panels):
            ax = axes[b, col_idx]
            im = ax.imshow(img_data, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    out_path = OUTPUT_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path.name}")


def plot_overview_and_diagnostics(
    original, incomplete, mask,
    mean_res, tr_res, tt_res,
    metrics, tr_history, tt_history
):
    """
    Generates RGB overview, accuracy comparison bars, convergence plots, and error maps.
    """
    def make_rgb(im):
        rgb = np.stack([im[:, :, 2], im[:, :, 1], im[:, :, 0]], axis=-1)
        return np.clip(np.nan_to_num(rgb, nan=1.0), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("Multispectral True-Color Composite (RGB: B04-B03-B02)", fontsize=13, fontweight="bold")

    rgb_panels = [
        (make_rgb(original), "Original True-Color"),
        (make_rgb(incomplete), "Masked (20% Missing)"),
        (mask[:, :, :3].any(axis=2), "Missing Pixels Map"),
        (make_rgb(mean_res), "Mean-fill Baseline"),
        (make_rgb(tr_res), "TR-ALS Reconstruction"),
        (make_rgb(tt_res), "TT-WOPT Reconstruction")
    ]

    for ax, (img, title) in zip(axes.flat, rgb_panels):
        if title == "Missing Pixels Map":
            ax.imshow(img, cmap="gray", interpolation="nearest")
        else:
            ax.imshow(img, interpolation="nearest")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(OUTPUT_DIR / "rgb_overview_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Accuracy Comparison Bar Charts
    method_names = list(metrics.keys())
    rmse_vals = [metrics[m]["RMSE"] for m in method_names]
    mae_vals = [metrics[m]["MAE"] for m in method_names]
    psnr_vals = [metrics[m]["PSNR_dB"] for m in method_names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    axes[0].bar(method_names, rmse_vals, color=colors, width=0.5)
    axes[0].set_title("Hidden-Entry RMSE (Lower is better)", fontweight="bold")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(method_names, mae_vals, color=colors, width=0.5)
    axes[1].set_title("Hidden-Entry MAE (Lower is better)", fontweight="bold")
    axes[1].set_ylabel("MAE")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    axes[2].bar(method_names, psnr_vals, color=colors, width=0.5)
    axes[2].set_title("Hidden-Entry PSNR (Higher is better)", fontweight="bold")
    axes[2].set_ylabel("PSNR (dB)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)

    fig.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Convergence Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    fig.suptitle("Convergence Behavior on Observed Entries", fontsize=12, fontweight="bold")

    ax1.plot(range(1, len(tr_history) + 1), tr_history, marker="o", color="#2ecc71", linewidth=2)
    ax1.set_title("TR-ALS Convergence")
    ax1.set_xlabel("ALS Sweep")
    ax1.set_ylabel("Observed RMSE")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(range(1, len(tt_history) + 1), tt_history, color="#3498db", linewidth=2)
    ax2.set_title("TT-WOPT Gradient Convergence")
    ax2.set_xlabel("Optimization Iteration")
    ax2.set_ylabel("Observed RMSE")
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.savefig(OUTPUT_DIR / "convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Error Difference Maps
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True)
    fig.suptitle("Absolute Error Maps (|Reconstruction - Original|)", fontsize=13, fontweight="bold")
    band_names = ["B02", "B03", "B04", "B08"]

    tr_err = np.abs(tr_res - original)
    tt_err = np.abs(tt_res - original)
    vmax_err = max(float(np.percentile(tr_err, 99)), float(np.percentile(tt_err, 99)), 0.1)

    for b in range(4):
        im1 = axes[0, b].imshow(tr_err[:, :, b], cmap="magma", vmin=0, vmax=vmax_err)
        axes[0, b].set_title(f"TR-ALS Error {band_names[b]}", fontsize=9, fontweight="bold")
        axes[0, b].axis("off")
        fig.colorbar(im1, ax=axes[0, b], fraction=0.046, pad=0.03)

        im2 = axes[1, b].imshow(tt_err[:, :, b], cmap="magma", vmin=0, vmax=vmax_err)
        axes[1, b].set_title(f"TT Error {band_names[b]}", fontsize=9, fontweight="bold")
        axes[1, b].axis("off")
        fig.colorbar(im2, ax=axes[1, b], fraction=0.046, pad=0.03)

    fig.savefig(OUTPUT_DIR / "error_difference_maps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 8. EXPORT RECONSTRUCTED GEOTIFF FILES
# ============================================================

def save_geotiff(filename, normalized_image, bounds, profile, row, col):
    """
    Denormalize back to original Sentinel-2 DN scale and write standard
    georeferenced multiband GeoTIFF with full affine transform, CRS, and nodata.
    """
    output = normalized_image.copy()
    for b, (low, high) in enumerate(bounds):
        output[:, :, b] = output[:, :, b] * (high - low) + low

    output = np.clip(output, 0, 65535).astype(np.uint16)
    window_transform = profile["transform"] * Affine.translation(col, row)

    profile_out = profile.copy()
    profile_out.update(
        driver="GTiff",
        height=output.shape[0],
        width=output.shape[1],
        count=output.shape[2],
        dtype="uint16",
        nodata=0,
        transform=window_transform
    )

    out_path = OUTPUT_DIR / filename
    with rasterio.open(out_path, "w", **profile_out) as dst:
        for b in range(output.shape[2]):
            dst.write(output[:, :, b], b + 1)
            dst.set_band_description(b + 1, BANDS[b].replace(".tif", ""))

    print(f"Saved GeoTIFF: {out_path.name}")


# ============================================================
# 9. MAIN EXECUTION WORKFLOW
# ============================================================

def main():
    print("=" * 70)
    print("Sentinel-2 Satellite Image Recovery: Tensor Ring vs. Tensor Train")
    print("=" * 70)

    print("\n[Step 1] Verifying band alignment and spatial metadata...")
    profile = verify_and_get_metadata()
    print(f"  All 4 bands verified: CRS={profile['crs']}, Resolution={profile['transform'][0]}m")

    row, col = PATCH_ROW, PATCH_COL
    if row is None or col is None:
        print("\n[Step 2] Locating optimal high-contrast spatial patch...")
        row, col = find_valid_patch(PATCH_SIZE)

    print(f"\n[Step 2] Loading patch at offset (row={row}, col={col}), size={PATCH_SIZE}x{PATCH_SIZE}...")
    raw_patch = load_patch(row, col, PATCH_SIZE)

    valid_mask = np.isfinite(raw_patch) & (raw_patch > 0)
    valid_count = int(np.all(valid_mask, axis=2).sum())
    total_pixels = PATCH_SIZE * PATCH_SIZE
    print(f"  Fully valid pixels across all 4 bands: {valid_count} / {total_pixels} ({valid_count/total_pixels*100:.1f}%)")

    if valid_count < total_pixels * 0.95:
        row, col = find_valid_patch(PATCH_SIZE)
        raw_patch = load_patch(row, col, PATCH_SIZE)
        print(f"  Relocated to row={row}, col={col}")

    print("\n[Step 3] Applying 2%-98% contrast percentile stretching per band...")
    normalized_patch, bounds = normalize_patch(raw_patch)
    for b, (lo, hi) in enumerate(bounds):
        print(f"  Band {BANDS[b]}: DN Range [{lo:.1f}, {hi:.1f}] -> [0.0, 1.0]")

    print(f"\n[Step 4] Generating {int(MISSING_RATIO*100)}% random missing-pixel mask (Seed={SEED})...")
    rng = np.random.default_rng(SEED)
    valid_entries = np.flatnonzero(np.isfinite(normalized_patch).ravel())
    num_hidden = int(MISSING_RATIO * len(valid_entries))
    hidden_indices = rng.choice(valid_entries, size=num_hidden, replace=False)

    test_mask = np.zeros(normalized_patch.shape, dtype=bool)
    test_mask.ravel()[hidden_indices] = True

    incomplete_patch = normalized_patch.copy()
    incomplete_patch[test_mask] = np.nan

    print(f"  Total tensor elements: {normalized_patch.size}")
    print(f"  Observed elements:    {np.sum(~test_mask)}")
    print(f"  Hidden test elements: {np.sum(test_mask)} ({np.mean(test_mask)*100:.1f}%)")

    print("\n[Step 5.1] Running Mean-fill baseline...")
    start_time = time.perf_counter()
    mean_raw_res = mean_fill(incomplete_patch)
    mean_time = time.perf_counter() - start_time

    print(f"\n[Step 5.2] Running Tensor Ring ALS (Rank={RANK}, Sweeps={TR_SWEEPS}, Reg={REG_LAMBDA})...")
    start_time = time.perf_counter()
    tr_raw_res, tr_history = run_tr_als(
        incomplete_patch,
        rank=RANK,
        sweeps=TR_SWEEPS,
        reg_lambda=REG_LAMBDA,
        sigma=TR_SIGMA,
        seed=SEED
    )
    tr_time = time.perf_counter() - start_time

    print(f"\n[Step 5.3] Running Algorithm 1: TT-WOPT (Rank={RANK}, Iterations={TT_ITERATIONS}, LR={LEARNING_RATE})...")
    start_time = time.perf_counter()
    tt_raw_res, tt_history = run_tt_wopt(
        incomplete_patch,
        rank=RANK,
        iterations=TT_ITERATIONS,
        learning_rate=LEARNING_RATE,
        reg_lambda=REG_LAMBDA,
        seed=SEED
    )
    tt_time = time.perf_counter() - start_time

    # Preserve known observed pixels in the final restored product
    mean_final = np.where(test_mask, mean_raw_res, normalized_patch)
    tr_final = np.where(test_mask, tr_raw_res, normalized_patch)
    tt_final = np.where(test_mask, tt_raw_res, normalized_patch)

    print("\n[Step 6] Computing hidden-entry metrics (strictly unobserved pixels)...")
    metrics = {
        "Mean-fill": evaluate_recovery(normalized_patch, mean_final, test_mask),
        "TR-ALS": evaluate_recovery(normalized_patch, tr_final, test_mask),
        "TT-WOPT": evaluate_recovery(normalized_patch, tt_final, test_mask)
    }

    metrics["Mean-fill"]["Runtime_seconds"] = mean_time
    metrics["TR-ALS"]["Runtime_seconds"] = tr_time
    metrics["TT-WOPT"]["Runtime_seconds"] = tt_time

    print("\n" + "-" * 65)
    print(f"{'Method':<12} | {'RMSE':<10} | {'MAE':<10} | {'PSNR (dB)':<10} | {'Runtime (s)':<10}")
    print("-" * 65)
    for name, res in metrics.items():
        print(f"{name:<12} | {res['RMSE']:<10.5f} | {res['MAE']:<10.5f} | {res['PSNR_dB']:<10.2f} | {res['Runtime_seconds']:<10.2f}")
    print("-" * 65)

    csv_path = OUTPUT_DIR / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "RMSE", "MAE", "PSNR_dB", "Test_entries", "Runtime_seconds"])
        for name, res in metrics.items():
            writer.writerow([name, res["RMSE"], res["MAE"], res["PSNR_dB"], res["Test_entries"], res["Runtime_seconds"]])
    print(f"Saved: {csv_path.name}")

    print("\n[Step 7] Generating scientific publication figures...")
    plot_method_grid(normalized_patch, incomplete_patch, tr_final, "TR-ALS", "TR_ALS_band_comparison.png")
    plot_method_grid(normalized_patch, incomplete_patch, tt_final, "TT-WOPT", "TT_completion_band_comparison.png")
    plot_method_grid(normalized_patch, incomplete_patch, mean_final, "Mean-fill", "Mean_fill_band_comparison.png")

    plot_overview_and_diagnostics(
        normalized_patch, incomplete_patch, test_mask,
        mean_final, tr_final, tt_final,
        metrics, tr_history, tt_history
    )
    print("Saved RGB overview, accuracy bars, convergence, and error maps.")

    print("\n[Step 8] Exporting reconstructed GIS-compatible multiband GeoTIFFs...")
    save_geotiff("TR_ALS_reconstruction.tif", tr_final, bounds, profile, row, col)
    save_geotiff("TT_reconstruction.tif", tt_final, bounds, profile, row, col)
    save_geotiff("Mean_fill_reconstruction.tif", mean_final, bounds, profile, row, col)

    print("\n" + "=" * 70)
    print("SUCCESS: Image recovery experiment completed successfully!")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
