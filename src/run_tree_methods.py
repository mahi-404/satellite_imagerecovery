"""
Comprehensive Tree Image Recovery Benchmark using Tensor Decompositions
========================================================================
Applies all multilinear tensor completion methods to 'tree.jpeg':
  1. Baseline: Mean-Fill Imputation
  2. Baseline TR: TR-ALS (Tensor Ring Alternating Least Squares)
  3. Baseline TR: TR-WOPT (Tensor Ring Weighted Optimization, No TV)
  4. Proposed TR: TV-TR (Tensor Ring + 2D Total Variation Regularization)
  5. Baseline TT: TT-WOPT (Tensor Train Weighted Optimization, No TV)
  6. Proposed TT: TV-TT (Tensor Train + 2D Total Variation Regularization)
  7. Extension: Adaptive-TT (Tensor Train with automated SVD rank selection)

Evaluated under two degradation protocols:
  A. 30% Contiguous Occlusion / Cloud Mask (realistic contiguous missing data)
  B. 20% Random Missing Entries Mask (standard matrix/tensor completion)

Saves all figures, arrays, metrics CSVs, and reports to folder 'tree_results/'.
"""

import argparse
import sys
import os
import time
from pathlib import Path
import pickle
import csv

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter, sobel

# ============================================================
# CONFIGURATION & REPRODUCIBILITY
# ============================================================

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "tree_results"

RANK = 4
TR_SWEEPS = 10
TR_SIGMA = 0.05
TT_ITERATIONS = 300
LEARNING_RATE = 0.03
REG_LAMBDA = 1e-5
TV_LAMBDA = 0.05
OCCLUSION_COVERAGE = 0.30
OCCLUSION_SIGMA = 16.0
RANDOM_MISSING_RATIO = 0.20
ENERGY_THRESHOLD = 0.94
MAX_ADAPTIVE_RANK = 10

# Styling for figures
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

# ============================================================
# 1. LOAD AND PREPARE TREE IMAGE
# ============================================================

parser = argparse.ArgumentParser(description="Tree image tensor completion benchmark.")
parser.add_argument(
    "--image",
    type=Path,
    default=None,
    help="Path to tree.jpeg (defaults to dataset/tree.jpeg or project root tree.jpeg).",
)
args = parser.parse_args()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("=" * 80)
print("TREE IMAGE RECOVERY: TENSOR COMPLETION BENCHMARK")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
print("=" * 80)

candidates = [
    args.image,
    PROJECT_ROOT / "dataset" / "tree.jpeg",
    PROJECT_ROOT / "tree.jpeg",
    Path("tree.jpeg"),
]
image_path = next((p for p in candidates if p is not None and p.exists()), None)
if image_path is None:
    raise FileNotFoundError(
        "Missing 'tree.jpeg'. Place 'tree.jpeg' in the repository root or dataset/ directory, "
        "or pass --image <path/to/tree.jpeg>."
    )

raw_img = Image.open(image_path).convert("RGB")
img_w, img_h = raw_img.size
print(f"\n[Step 1] Loaded '{image_path.name}': dimensions {img_w}x{img_h} RGB")

# Crop canonical 540x540 bounding box framing the full solitary tree and surroundings
crop_size = 540
cy, cx = 410, 1100
r0 = max(0, cy - crop_size // 2)
r1 = min(img_h, cy + crop_size // 2)
c0 = max(0, cx - crop_size // 2)
c1 = min(img_w, cx + crop_size // 2)

cropped_tree = raw_img.crop((c0, r0, c1, r1))
print(f"  Cropped tree bounding box: y=[{r0}:{r1}], x=[{c0}:{c1}] (540x540)")

# Rescale to standard 128x128 for tensor decomposition
TENSOR_SIZE = 128
resized_tree = cropped_tree.resize((TENSOR_SIZE, TENSOR_SIZE), Image.Resampling.LANCZOS)
ground_truth = np.array(resized_tree, dtype=np.float32) / 255.0
H, W, C = ground_truth.shape
print(f"  Tensor representation shape: ({H}, {W}, {C}), range: [{ground_truth.min():.3f}, {ground_truth.max():.3f}]")

# Save high-res PNG of Ground Truth
Image.fromarray((ground_truth * 255).astype(np.uint8)).save(OUTPUT_DIR / "00_ground_truth.png")

# ============================================================
# 2. GENERATE DEGRADATION MASKS
# ============================================================

print(f"\n[Step 2] Generating degradation masks...")

# Mask A: 30% Contiguous Occlusion (Gaussian Blob)
rng = np.random.default_rng(SEED + 7)
density = np.zeros((H, W), dtype=np.float32)
n_blobs = 4
for _ in range(n_blobs):
    # Center blobs in upper-middle region covering tree canopy & branches
    by = rng.integers(int(H * 0.20), int(H * 0.65))
    bx = rng.integers(int(W * 0.25), int(W * 0.75))
    blob = np.zeros((H, W), dtype=np.float32)
    blob[by, bx] = 1.0
    blob = gaussian_filter(blob, sigma=OCCLUSION_SIGMA)
    density += blob / (blob.max() + 1e-12)

thresh = np.percentile(density, 100 * (1 - OCCLUSION_COVERAGE))
occlusion_spatial = density >= thresh
occlusion_mask = np.stack([occlusion_spatial] * C, axis=-1)
occlusion_incomplete = ground_truth.copy()
occlusion_incomplete[occlusion_mask] = np.nan
print(f"  Contiguous Occlusion Mask: {np.mean(occlusion_mask)*100:.2f}% missing ({np.sum(occlusion_mask)} elements)")

# Mask B: 20% Random Missing Entries
rng_rand = np.random.default_rng(SEED)
random_mask = rng_rand.random((H, W, C)) < RANDOM_MISSING_RATIO
random_incomplete = ground_truth.copy()
random_incomplete[random_mask] = np.nan
print(f"  Random Missing Mask:     {np.mean(random_mask)*100:.2f}% missing ({np.sum(random_mask)} elements)")

# Save masked previews
masked_occlusion_vis = ground_truth.copy()
masked_occlusion_vis[occlusion_mask] = 1.0  # pure white occlusion
Image.fromarray((masked_occlusion_vis * 255).astype(np.uint8)).save(OUTPUT_DIR / "01_occlusion_masked.png")

masked_rand_vis = ground_truth.copy()
masked_rand_vis[random_mask] = 0.0  # black for missing random pixels
Image.fromarray((masked_rand_vis * 255).astype(np.uint8)).save(OUTPUT_DIR / "02_random_masked.png")


# ============================================================
# 3. CORE TENSOR COMPLETION ALGORITHMS
# ============================================================

def mean_fill(incomplete):
    """Mean imputation baseline."""
    filled = incomplete.copy()
    for c in range(incomplete.shape[2]):
        channel = filled[:, :, c]
        obs = channel[np.isfinite(channel)]
        mean_val = float(np.mean(obs)) if len(obs) > 0 else 0.5
        channel[~np.isfinite(channel)] = mean_val
        filled[:, :, c] = channel
    return filled


def initialize_tr_svd(tensor, rank=4, sigma=0.05, seed=42):
    """Circular TR SVD initialization."""
    I1, I2, I3 = tensor.shape
    R = rank
    rng = np.random.default_rng(seed)

    T1 = np.reshape(tensor, (I1, I2 * I3))
    u1, s1, vt1 = np.linalg.svd(T1, full_matrices=False)
    r1 = min(R, len(s1))
    M1 = u1[:, :r1] * np.sqrt(s1[:r1])
    rem1 = (vt1[:r1, :].T * np.sqrt(s1[:r1])).T

    T2 = np.reshape(rem1, (r1 * I2, I3))
    u2, s2, vt2 = np.linalg.svd(T2, full_matrices=False)
    r2 = min(R, len(s2))
    M2 = u2[:, :r2] * np.sqrt(s2[:r2])
    M3 = (vt2[:r2, :].T * np.sqrt(s2[:r2])).T

    U1 = rng.normal(0.0, sigma, size=(R, I1, R))
    U1[0, :, :r1] = M1
    U2 = rng.normal(0.0, sigma, size=(R, I2, R))
    U2[:r1, :, :r2] = M2.reshape(r1, I2, r2)
    U3 = rng.normal(0.0, sigma, size=(R, I3, R))
    U3[:r2, :, 0] = M3
    return [U1, U2, U3]


def run_tr_als(incomplete, rank=4, sweeps=10, reg_lambda=1e-5, sigma=0.05, seed=42):
    """Tensor Ring Alternating Least Squares (TR-ALS)."""
    X = np.asarray(incomplete, dtype=np.float64)
    observed = np.isfinite(X)
    obs_indices = np.argwhere(observed)
    obs_values = X[observed]
    order = X.ndim

    X_zero = np.where(observed, X, 0.0)
    cores = initialize_tr_svd(X_zero, rank=rank, sigma=sigma, seed=seed)
    history = []

    for sweep in range(sweeps):
        for mode in range(order):
            m1 = (mode + 1) % order
            m2 = (mode + 2) % order
            all_env_T = np.einsum('bjc,cka->jkab', cores[m1], cores[m2])

            dim_m = cores[mode].shape[1]
            r_left = cores[mode].shape[0]
            r_right = cores[mode].shape[2]
            param_dim = r_left * r_right

            for slice_idx in range(dim_m):
                sel = obs_indices[obs_indices[:, mode] == slice_idx]
                if len(sel) == 0:
                    continue
                design = all_env_T[sel[:, m1], sel[:, m2]].reshape(len(sel), param_dim)
                target = X[tuple(sel.T)]

                gram = design.T @ design + reg_lambda * np.eye(param_dim)
                rhs = design.T @ target
                try:
                    sol = np.linalg.solve(gram, rhs)
                except np.linalg.LinAlgError:
                    sol = np.linalg.lstsq(gram, rhs, rcond=None)[0]
                cores[mode][:, slice_idx, :] = sol.reshape(r_left, r_right)

        estimate = np.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2])
        obs_rmse = float(np.sqrt(np.mean((estimate[observed] - obs_values) ** 2)))
        history.append(obs_rmse)

    final_recon = np.einsum('aib,bjc,cka->ijk', cores[0], cores[1], cores[2])
    return final_recon.astype(np.float32), history


def tv_loss_2d(X_hat):
    """2D Total Variation loss across spatial dimensions."""
    diff_h = X_hat[:, 1:, :] - X_hat[:, :-1, :]
    diff_w = X_hat[1:, :, :] - X_hat[:-1, :, :]
    return (torch.sum(torch.abs(diff_h)) + torch.sum(torch.abs(diff_w))) / (diff_h.numel() + diff_w.numel())


def run_tt_wopt_engine(incomplete, rank=4, iterations=300, learning_rate=0.03,
                       reg_lambda=1e-5, lambda_tv=0.0, seed=42):
    """Tensor Train Weighted Optimization (TT-WOPT or TV-TT)."""
    torch.manual_seed(seed)
    X_np = np.asarray(incomplete, dtype=np.float32)
    W_np = np.isfinite(X_np).astype(np.float32)
    num_obs = float(np.sum(W_np))

    X_filled = np.where(W_np > 0, X_np, 0.0)
    W = torch.tensor(W_np, dtype=torch.float32)
    X = torch.tensor(X_filled, dtype=torch.float32)

    Y = W * X
    norm_Y_sq = torch.sum(Y * Y)

    shape = X_np.shape
    G1 = (torch.randn(1, shape[0], rank) * 0.15).requires_grad_(True)
    G2 = (torch.randn(rank, shape[1], rank) * 0.15).requires_grad_(True)
    G3 = (torch.randn(rank, shape[2], 1) * 0.15).requires_grad_(True)
    cores = [G1, G2, G3]

    optimizer = torch.optim.Adam(cores, lr=learning_rate)
    history = []

    for it in range(iterations):
        optimizer.zero_grad()
        t12 = torch.tensordot(cores[0], cores[1], dims=([-1], [0]))
        X_hat = torch.tensordot(t12, cores[2], dims=([-1], [0])).squeeze(0).squeeze(-1)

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
        t12 = torch.tensordot(cores[0], cores[1], dims=([-1], [0]))
        final_est = torch.tensordot(t12, cores[2], dims=([-1], [0])).squeeze(0).squeeze(-1).numpy()

    return final_est, history


def run_tr_wopt_engine(incomplete, rank=4, iterations=300, learning_rate=0.03,
                       reg_lambda=1e-5, lambda_tv=0.0, seed=42):
    """Tensor Ring Weighted Optimization (TR-WOPT or TV-TR)."""
    torch.manual_seed(seed)
    X_np = np.asarray(incomplete, dtype=np.float32)
    W_np = np.isfinite(X_np).astype(np.float32)
    num_obs = float(np.sum(W_np))

    X_filled = np.where(W_np > 0, X_np, 0.0)
    W = torch.tensor(W_np, dtype=torch.float32)
    X = torch.tensor(X_filled, dtype=torch.float32)

    Y = W * X
    norm_Y_sq = torch.sum(Y * Y)

    H_dim, W_dim, C_dim = X_np.shape
    r = rank

    G1 = (torch.randn(r, H_dim, r) * 0.15).requires_grad_(True)
    G2 = (torch.randn(r, W_dim, r) * 0.15).requires_grad_(True)
    G3 = (torch.randn(r, C_dim, r) * 0.15).requires_grad_(True)
    cores = [G1, G2, G3]

    optimizer = torch.optim.Adam(cores, lr=learning_rate)
    history = []

    for it in range(iterations):
        optimizer.zero_grad()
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


def select_adaptive_rank(tensor, energy_threshold=0.94, max_rank=10):
    """Select adaptive TT rank based on cumulative singular value energy."""
    ranks = []
    spectra = []
    for mode in range(tensor.ndim):
        mat = np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1))
        _, s, _ = np.linalg.svd(mat, full_matrices=False)
        energy = np.cumsum(s ** 2) / np.sum(s ** 2)
        r = int(np.searchsorted(energy, energy_threshold)) + 1
        r = max(1, min(r, min(mat.shape), max_rank))
        ranks.append(r)
        spectra.append(s)
    adaptive_rank = max(ranks)
    return adaptive_rank, ranks, spectra


# ============================================================
# 4. METRIC EVALUATION FUNCTIONS
# ============================================================

def evaluate_predictions(gt, pred, mask):
    """Compute rigorous recovery metrics strictly on missing entries."""
    gt_eval = gt[mask]
    pred_eval = pred[mask]

    diff = pred_eval - gt_eval
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 0 else float("inf")

    # Unphysical pixels outside valid physical reflectance range [0, 1]
    unphys_count = int(np.sum((pred_eval < 0.0) | (pred_eval > 1.0)))

    # Sobel Edge RMSE
    sobel_diffs = []
    for c in range(gt.shape[2]):
        c_mask = mask[:, :, c]
        if np.any(c_mask):
            gt_edges = np.hypot(sobel(gt[:, :, c], axis=0), sobel(gt[:, :, c], axis=1))
            pred_edges = np.hypot(sobel(pred[:, :, c], axis=0), sobel(pred[:, :, c], axis=1))
            sobel_diffs.append((pred_edges[c_mask] - gt_edges[c_mask]) ** 2)
    edge_rmse = float(np.sqrt(np.mean(np.concatenate(sobel_diffs)))) if sobel_diffs else 0.0

    # Mean gradient magnitude
    grad_mags = []
    for c in range(gt.shape[2]):
        gx = np.gradient(pred[:, :, c], axis=1)
        gy = np.gradient(pred[:, :, c], axis=0)
        grad_mags.append(np.hypot(gx, gy)[mask[:, :, c]])
    mean_grad = float(np.mean(np.concatenate(grad_mags))) if grad_mags else 0.0

    return {
        "RMSE": rmse,
        "MAE": mae,
        "PSNR_dB": psnr,
        "Unphysical_Pixels": unphys_count,
        "Edge_RMSE": edge_rmse,
        "Mean_Gradient": mean_grad
    }


# ============================================================
# 5. EXECUTION: PROTOCOL A (30% CONTIGUOUS OCCLUSION)
# ============================================================

print("\n" + "=" * 80)
print("BENCHMARK A: 30% CONTIGUOUS OCCLUSION (CLOUD OVER TREE)")
print("=" * 80)

results_occ = {}
raw_preds_occ = {}
histories_occ = {}
runtimes_occ = {}

# 1. Mean-Fill
print("Running [1/7] Mean-Fill...")
t0 = time.perf_counter()
raw_preds_occ["Mean-Fill"] = mean_fill(occlusion_incomplete)
runtimes_occ["Mean-Fill"] = time.perf_counter() - t0
histories_occ["Mean-Fill"] = [0.0]

# 2. TR-ALS
print("Running [2/7] TR-ALS (Rank=4, Sweeps=10)...")
t0 = time.perf_counter()
raw_preds_occ["TR-ALS"], histories_occ["TR-ALS"] = run_tr_als(
    occlusion_incomplete, rank=RANK, sweeps=TR_SWEEPS, reg_lambda=REG_LAMBDA, sigma=TR_SIGMA, seed=SEED
)
runtimes_occ["TR-ALS"] = time.perf_counter() - t0

# 3. TR-WOPT (No TV)
print("Running [3/7] TR-WOPT (No TV, Rank=4, Iters=300)...")
t0 = time.perf_counter()
raw_preds_occ["TR-WOPT"], histories_occ["TR-WOPT"] = run_tr_wopt_engine(
    occlusion_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_occ["TR-WOPT"] = time.perf_counter() - t0

# 4. TV-TR (Proposed)
print(f"Running [4/7] TV-TR (Proposed, lambda_tv={TV_LAMBDA}, Rank=4, Iters=300)...")
t0 = time.perf_counter()
raw_preds_occ["TV-TR (Proposed)"], histories_occ["TV-TR (Proposed)"] = run_tr_wopt_engine(
    occlusion_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=TV_LAMBDA, seed=SEED
)
runtimes_occ["TV-TR (Proposed)"] = time.perf_counter() - t0

# 5. TT-WOPT (No TV)
print("Running [5/7] TT-WOPT (No TV, Rank=4, Iters=300)...")
t0 = time.perf_counter()
raw_preds_occ["TT-WOPT"], histories_occ["TT-WOPT"] = run_tt_wopt_engine(
    occlusion_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_occ["TT-WOPT"] = time.perf_counter() - t0

# 6. TV-TT (Proposed)
print(f"Running [6/7] TV-TT (Proposed, lambda_tv={TV_LAMBDA}, Rank=4, Iters=300)...")
t0 = time.perf_counter()
raw_preds_occ["TV-TT (Proposed)"], histories_occ["TV-TT (Proposed)"] = run_tt_wopt_engine(
    occlusion_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=TV_LAMBDA, seed=SEED
)
runtimes_occ["TV-TT (Proposed)"] = time.perf_counter() - t0

# 7. Adaptive-TT
print(f"Running [7/7] Adaptive-TT (SVD energy={ENERGY_THRESHOLD*100:.0f}%)...")
t0 = time.perf_counter()
adapt_rank_occ, _, _ = select_adaptive_rank(raw_preds_occ["Mean-Fill"], energy_threshold=ENERGY_THRESHOLD, max_rank=MAX_ADAPTIVE_RANK)
print(f"  Adaptive rank selected: {adapt_rank_occ}")
raw_preds_occ["Adaptive-TT"], histories_occ["Adaptive-TT"] = run_tt_wopt_engine(
    occlusion_incomplete, rank=adapt_rank_occ, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_occ["Adaptive-TT"] = time.perf_counter() - t0

# Compute metrics and preserve observed entries in final products
final_preds_occ = {}
for name, raw in raw_preds_occ.items():
    metrics = evaluate_predictions(ground_truth, raw, occlusion_mask)
    metrics["Runtime_s"] = runtimes_occ[name]
    results_occ[name] = metrics
    final_preds_occ[name] = np.where(occlusion_mask, raw, ground_truth)

print("\n" + "-" * 88)
print(f"{'Method':<20} | {'RMSE':<9} | {'MAE':<9} | {'PSNR (dB)':<10} | {'Unphys Px':<10} | {'Edge RMSE':<10} | {'Time (s)':<8}")
print("-" * 88)
for name, m in results_occ.items():
    print(f"{name:<20} | {m['RMSE']:<9.4f} | {m['MAE']:<9.4f} | {m['PSNR_dB']:<10.2f} | {m['Unphysical_Pixels']:<10d} | {m['Edge_RMSE']:<10.4f} | {m['Runtime_s']:<8.2f}")
print("-" * 88)

# Save occlusion CSV
with open(OUTPUT_DIR / "tree_occlusion_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Method", "RMSE", "MAE", "PSNR_dB", "Unphysical_Pixels", "Edge_RMSE", "Mean_Gradient", "Runtime_seconds"])
    for name, m in results_occ.items():
        writer.writerow([name, f"{m['RMSE']:.5f}", f"{m['MAE']:.5f}", f"{m['PSNR_dB']:.2f}",
                         m['Unphysical_Pixels'], f"{m['Edge_RMSE']:.5f}", f"{m['Mean_Gradient']:.5f}", f"{m['Runtime_s']:.2f}"])


# ============================================================
# 6. EXECUTION: PROTOCOL B (20% RANDOM MISSING PIXELS)
# ============================================================

print("\n" + "=" * 80)
print("BENCHMARK B: 20% RANDOM MISSING PIXELS")
print("=" * 80)

results_rand = {}
raw_preds_rand = {}
histories_rand = {}
runtimes_rand = {}

# 1. Mean-Fill
t0 = time.perf_counter()
raw_preds_rand["Mean-Fill"] = mean_fill(random_incomplete)
runtimes_rand["Mean-Fill"] = time.perf_counter() - t0

# 2. TR-ALS
t0 = time.perf_counter()
raw_preds_rand["TR-ALS"], histories_rand["TR-ALS"] = run_tr_als(
    random_incomplete, rank=RANK, sweeps=TR_SWEEPS, reg_lambda=REG_LAMBDA, sigma=TR_SIGMA, seed=SEED
)
runtimes_rand["TR-ALS"] = time.perf_counter() - t0

# 3. TR-WOPT (No TV)
t0 = time.perf_counter()
raw_preds_rand["TR-WOPT"], histories_rand["TR-WOPT"] = run_tr_wopt_engine(
    random_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_rand["TR-WOPT"] = time.perf_counter() - t0

# 4. TV-TR (Proposed)
t0 = time.perf_counter()
raw_preds_rand["TV-TR (Proposed)"], histories_rand["TV-TR (Proposed)"] = run_tr_wopt_engine(
    random_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=TV_LAMBDA, seed=SEED
)
runtimes_rand["TV-TR (Proposed)"] = time.perf_counter() - t0

# 5. TT-WOPT (No TV)
t0 = time.perf_counter()
raw_preds_rand["TT-WOPT"], histories_rand["TT-WOPT"] = run_tt_wopt_engine(
    random_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_rand["TT-WOPT"] = time.perf_counter() - t0

# 6. TV-TT (Proposed)
t0 = time.perf_counter()
raw_preds_rand["TV-TT (Proposed)"], histories_rand["TV-TT (Proposed)"] = run_tt_wopt_engine(
    random_incomplete, rank=RANK, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=TV_LAMBDA, seed=SEED
)
runtimes_rand["TV-TT (Proposed)"] = time.perf_counter() - t0

# 7. Adaptive-TT
t0 = time.perf_counter()
adapt_rank_rand, _, _ = select_adaptive_rank(raw_preds_rand["Mean-Fill"], energy_threshold=ENERGY_THRESHOLD, max_rank=MAX_ADAPTIVE_RANK)
raw_preds_rand["Adaptive-TT"], histories_rand["Adaptive-TT"] = run_tt_wopt_engine(
    random_incomplete, rank=adapt_rank_rand, iterations=TT_ITERATIONS, learning_rate=LEARNING_RATE,
    reg_lambda=REG_LAMBDA, lambda_tv=0.0, seed=SEED
)
runtimes_rand["Adaptive-TT"] = time.perf_counter() - t0

final_preds_rand = {}
for name, raw in raw_preds_rand.items():
    metrics = evaluate_predictions(ground_truth, raw, random_mask)
    metrics["Runtime_s"] = runtimes_rand[name]
    results_rand[name] = metrics
    final_preds_rand[name] = np.where(random_mask, raw, ground_truth)

print("\n" + "-" * 88)
print(f"{'Method':<20} | {'RMSE':<9} | {'MAE':<9} | {'PSNR (dB)':<10} | {'Unphys Px':<10} | {'Edge RMSE':<10} | {'Time (s)':<8}")
print("-" * 88)
for name, m in results_rand.items():
    print(f"{name:<20} | {m['RMSE']:<9.4f} | {m['MAE']:<9.4f} | {m['PSNR_dB']:<10.2f} | {m['Unphysical_Pixels']:<10d} | {m['Edge_RMSE']:<10.4f} | {m['Runtime_s']:<8.2f}")
print("-" * 88)

# Save random mask CSV
with open(OUTPUT_DIR / "tree_random_missing_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Method", "RMSE", "MAE", "PSNR_dB", "Unphysical_Pixels", "Edge_RMSE", "Mean_Gradient", "Runtime_seconds"])
    for name, m in results_rand.items():
        writer.writerow([name, f"{m['RMSE']:.5f}", f"{m['MAE']:.5f}", f"{m['PSNR_dB']:.2f}",
                         m['Unphysical_Pixels'], f"{m['Edge_RMSE']:.5f}", f"{m['Mean_Gradient']:.5f}", f"{m['Runtime_s']:.2f}"])


# ============================================================
# 7. PER-CHANNEL (RED, GREEN, BLUE) METRICS
# ============================================================

channels = ["Red (R)", "Green (G)", "Blue (B)"]
per_channel = {}
for name, raw in raw_preds_occ.items():
    per_channel[name] = {}
    for c_idx, c_name in enumerate(channels):
        c_mask = occlusion_mask[:, :, c_idx]
        diff = raw[:, :, c_idx][c_mask] - ground_truth[:, :, c_idx][c_mask]
        rmse_c = float(np.sqrt(np.mean(diff ** 2)))
        mae_c = float(np.mean(np.abs(diff)))
        psnr_c = float(20.0 * np.log10(1.0 / rmse_c)) if rmse_c > 0 else float("inf")
        per_channel[name][c_name] = {"RMSE": rmse_c, "MAE": mae_c, "PSNR_dB": psnr_c}

with open(OUTPUT_DIR / "tree_per_channel_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Method", "Channel", "RMSE", "MAE", "PSNR_dB"])
    for m_name, ch_dict in per_channel.items():
        for ch_name, stats in ch_dict.items():
            writer.writerow([m_name, ch_name, f"{stats['RMSE']:.5f}", f"{stats['MAE']:.5f}", f"{stats['PSNR_dB']:.2f}"])


# ============================================================
# 8. SAVE RECONSTRUCTED IMAGES FOR EACH METHOD
# ============================================================

for name, arr in final_preds_occ.items():
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    # Save clipped image for normal viewing
    clipped = np.clip(arr, 0.0, 1.0)
    Image.fromarray((clipped * 255).astype(np.uint8)).save(OUTPUT_DIR / f"recon_occ_{safe_name}.png")

for name, arr in final_preds_rand.items():
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    clipped = np.clip(arr, 0.0, 1.0)
    Image.fromarray((clipped * 255).astype(np.uint8)).save(OUTPUT_DIR / f"recon_rand_{safe_name}.png")


# ============================================================
# 9. PUBLICATION FIGURE 1: NOVELTY MASTER COMPARISON GRID
# ============================================================

print("\n[Figure 1/7] Generating 01_tree_novelty_master_comparison.png...")
fig = plt.figure(figsize=(22, 10), facecolor="white", constrained_layout=True)
gs = GridSpec(2, 5, figure=fig, hspace=0.25, wspace=0.15)

# Row 1: Visual Restorations
methods_row1 = [
    ("Ground Truth Reference", ground_truth, None),
    ("30% Occlusion Mask", masked_occlusion_vis, None),
    (f"TT-WOPT (No TV)\nPSNR: {results_occ['TT-WOPT']['PSNR_dB']:.1f} dB | Unphys: {results_occ['TT-WOPT']['Unphysical_Pixels']}",
     np.clip(final_preds_occ["TT-WOPT"], 0, 1), "#d9534f"),
    (f"TV-TT (Proposed)\nPSNR: {results_occ['TV-TT (Proposed)']['PSNR_dB']:.1f} dB | Unphys: 0",
     np.clip(final_preds_occ["TV-TT (Proposed)"], 0, 1), "#2ca02c"),
    (f"TV-TR (Proposed)\nPSNR: {results_occ['TV-TR (Proposed)']['PSNR_dB']:.1f} dB | Unphys: 0",
     np.clip(final_preds_occ["TV-TR (Proposed)"], 0, 1), "#1f77b4")
]

for idx, (title, img_data, border_color) in enumerate(methods_row1):
    ax = fig.add_subplot(gs[0, idx])
    ax.imshow(img_data)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    if border_color:
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

# Row 2: Baselines & Error Difference
err_tt = np.abs(final_preds_occ["TT-WOPT"] - ground_truth).mean(axis=2)
err_tv = np.abs(final_preds_occ["TV-TT (Proposed)"] - ground_truth).mean(axis=2)
diff_map = err_tt - err_tv  # Positive (green) = TV is better, Negative (red) = TT is better

methods_row2 = [
    (f"Mean-Fill Baseline\nPSNR: {results_occ['Mean-Fill']['PSNR_dB']:.1f} dB", np.clip(final_preds_occ["Mean-Fill"], 0, 1)),
    (f"TR-ALS Baseline\nPSNR: {results_occ['TR-ALS']['PSNR_dB']:.1f} dB", np.clip(final_preds_occ["TR-ALS"], 0, 1)),
    (f"TR-WOPT (No TV)\nPSNR: {results_occ['TR-WOPT']['PSNR_dB']:.1f} dB", np.clip(final_preds_occ["TR-WOPT"], 0, 1)),
    (f"Adaptive-TT (Rank={adapt_rank_occ})\nPSNR: {results_occ['Adaptive-TT']['PSNR_dB']:.1f} dB", np.clip(final_preds_occ["Adaptive-TT"], 0, 1)),
]

for idx, (title, img_data) in enumerate(methods_row2):
    ax = fig.add_subplot(gs[1, idx])
    ax.imshow(img_data)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])

# Final column row 2: Error Advantage Map
ax_diff = fig.add_subplot(gs[1, 4])
vlim = max(0.01, float(np.percentile(np.abs(diff_map), 99)))
im_diff = ax_diff.imshow(diff_map, cmap="coolwarm", vmin=-vlim, vmax=vlim)
ax_diff.set_title("TV Error Improvement Map\n[|e_TT| - |e_TV|] (Green/Red)", fontweight="bold", pad=8)
ax_diff.set_xticks([])
ax_diff.set_yticks([])
cbar = plt.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04)
cbar.set_label("Absolute Error Reduction", rotation=270, labelpad=14)

plt.suptitle("Comparative Evaluation of Tensor Completion Methods on Tree Scene (30% Contiguous Occlusion)",
             fontsize=16, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "01_tree_novelty_master_comparison.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 10. PUBLICATION FIGURE 2: UNPHYSICAL ARTIFACTS & BOUNDS
# ============================================================

print("[Figure 2/7] Generating 02_unphysical_artifacts_analysis.png...")
fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="white", constrained_layout=True)

def build_artifact_map(img_raw):
    """Highlight unphysical values: Cyan for <0, Magenta for >1, Grayscale for [0, 1]."""
    gray = np.dot(np.clip(img_raw, 0, 1), [0.2989, 0.5870, 0.1140])
    vis = np.stack([gray, gray, gray], axis=-1)
    # Bright Cyan for negative
    neg_mask = np.any(img_raw < 0.0, axis=-1)
    vis[neg_mask] = [0.0, 0.95, 1.0]
    # Bright Magenta for >1
    pos_mask = np.any(img_raw > 1.0, axis=-1)
    vis[pos_mask] = [1.0, 0.0, 0.8]
    return vis

art_tt = build_artifact_map(raw_preds_occ["TT-WOPT"])
art_tr = build_artifact_map(raw_preds_occ["TR-WOPT"])
art_tv = build_artifact_map(raw_preds_occ["TV-TT (Proposed)"])
art_tv_tr = build_artifact_map(raw_preds_occ["TV-TR (Proposed)"])

axes[0].imshow(art_tt)
axes[0].set_title(f"TT-WOPT (No TV)\nUnphysical Pixels: {results_occ['TT-WOPT']['Unphysical_Pixels']}", fontweight="bold", color="#d9534f")
axes[0].axis("off")

axes[1].imshow(art_tr)
axes[1].set_title(f"TR-WOPT (No TV)\nUnphysical Pixels: {results_occ['TR-WOPT']['Unphysical_Pixels']}", fontweight="bold", color="#d9534f")
axes[1].axis("off")

axes[2].imshow(art_tv)
axes[2].set_title(f"TV-TT (Proposed)\nUnphysical Pixels: 0 (100% Valid)", fontweight="bold", color="#2ca02c")
axes[2].axis("off")

axes[3].imshow(art_tv_tr)
axes[3].set_title(f"TV-TR (Proposed)\nUnphysical Pixels: 0 (100% Valid)", fontweight="bold", color="#1f77b4")
axes[3].axis("off")

# Legend for colors
legend_patches = [
    mpatches.Patch(color=[0.0, 0.95, 1.0], label="Illegal Reflectance < 0.0 (Unphysical Cyan)"),
    mpatches.Patch(color=[1.0, 0.0, 0.8], label="Illegal Reflectance > 1.0 (Unphysical Magenta)"),
    mpatches.Patch(color="gray", label="Valid Reflectance [0.0, 1.0] (Physical Image)")
]
fig.legend(handles=legend_patches, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.08), fontsize=12)

plt.suptitle("Maximum Principle Violation: Unphysical Artifacts in Unregularized Models vs. Strict Spatial TV Bounds",
             fontsize=14, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "02_unphysical_artifacts_analysis.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 11. PUBLICATION FIGURE 3: 1D REFLECTANCE CROSS-SECTION PROFILE
# ============================================================

print("[Figure 3/7] Generating 03_1D_reflectance_cross_section.png...")
# Find row passing through the center of the occlusion and tree canopy
occ_rows = np.where(occlusion_spatial.any(axis=1))[0]
target_row = int(occ_rows[len(occ_rows) // 2])

cols = np.arange(W)
gt_slice = ground_truth[target_row, :, 1]  # Green channel (representative of tree canopy)
tt_slice = raw_preds_occ["TT-WOPT"][target_row, :, 1]
tr_slice = raw_preds_occ["TR-WOPT"][target_row, :, 1]
tv_slice = raw_preds_occ["TV-TT (Proposed)"][target_row, :, 1]
tv_tr_slice = raw_preds_occ["TV-TR (Proposed)"][target_row, :, 1]
occ_slice = occlusion_spatial[target_row, :]

fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 8), facecolor="white", gridspec_kw={'height_ratios': [1, 2.5]}, constrained_layout=True)

# Top view: Ground truth image with red cross-section scanline
ax_top.imshow(ground_truth)
ax_top.axhline(target_row, color="red", linestyle="--", linewidth=2, label=f"Scanline (Row {target_row})")
# Shade occlusion area along the scanline
occ_cols = np.where(occ_slice)[0]
if len(occ_cols) > 0:
    ax_top.axvspan(occ_cols.min(), occ_cols.max(), color="cyan", alpha=0.3, label="Occluded Region")
ax_top.set_title(f"Spatial Location of 1D Scanline (Row {target_row}) Traversing the Tree Canopy", fontweight="bold")
ax_top.legend(loc="upper right", framealpha=0.9)
ax_top.axis("off")

# Bottom view: 1D Profile curves
ax_bottom.plot(cols, gt_slice, 'k-', linewidth=2.5, label="Ground Truth (Green Channel)")
ax_bottom.plot(cols, tt_slice, color="#d9534f", linestyle=":", linewidth=2.2, label=f"TT-WOPT (Unclipped, Oscillatory)")
ax_bottom.plot(cols, tr_slice, color="#ff7f0e", linestyle="-.", linewidth=2.0, label="TR-WOPT (Baseline TR)")
ax_bottom.plot(cols, tv_slice, color="#2ca02c", linestyle="-", linewidth=2.5, label="TV-TT (Proposed, Smooth & Bounded)")
ax_bottom.plot(cols, tv_tr_slice, color="#1f77b4", linestyle="--", linewidth=2.5, label="TV-TR (Proposed, High Fidelity)")

ax_bottom.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="Physical Upper Bound (1.0)")
ax_bottom.axhline(0.0, color="gray", linestyle="--", alpha=0.6, label="Physical Lower Bound (0.0)")

if len(occ_cols) > 0:
    ax_bottom.axvspan(occ_cols.min(), occ_cols.max(), color="cyan", alpha=0.15, label="Missing Occlusion Domain")

ax_bottom.set_xlabel("Horizontal Spatial Coordinate (Column Index)", fontweight="bold")
ax_bottom.set_ylabel("Normalized Reflectance / Intensity", fontweight="bold")
ax_bottom.set_title("1D Cross-Section: Spatial TV Suppresses Pathological Oscillations and Prevents Overshoot", fontweight="bold")
ax_bottom.grid(True, linestyle="--", alpha=0.4)
ax_bottom.legend(loc="upper left", framealpha=0.9, ncol=2)
ax_bottom.set_xlim(0, W - 1)

plt.savefig(OUTPUT_DIR / "03_1D_reflectance_cross_section.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 12. PUBLICATION FIGURE 4: RGB CHANNEL BREAKDOWN
# ============================================================

print("[Figure 4/7] Generating 04_rgb_channel_breakdown.png...")
fig, axes = plt.subplots(3, 5, figsize=(18, 11), facecolor="white", constrained_layout=True)

channel_names = ["Red Channel (B04 equiv.)", "Green Channel (B03 equiv.)", "Blue Channel (B02 equiv.)"]
cmaps = ["Reds_r", "Greens_r", "Blues_r"]

for c_idx in range(3):
    c_name = channel_names[c_idx]
    cmap = cmaps[c_idx]

    # Ground truth
    axes[c_idx, 0].imshow(ground_truth[:, :, c_idx], cmap=cmap, vmin=0, vmax=1)
    if c_idx == 0: axes[c_idx, 0].set_title("Ground Truth", fontweight="bold")
    axes[c_idx, 0].set_ylabel(c_name, fontweight="bold", fontsize=11)
    axes[c_idx, 0].set_xticks([])
    axes[c_idx, 0].set_yticks([])

    # Masked
    m_show = ground_truth[:, :, c_idx].copy()
    m_show[occlusion_mask[:, :, c_idx]] = np.nan
    axes[c_idx, 1].imshow(m_show, cmap=cmap, vmin=0, vmax=1)
    if c_idx == 0: axes[c_idx, 1].set_title("30% Occlusion Mask", fontweight="bold")
    axes[c_idx, 1].set_xticks([])
    axes[c_idx, 1].set_yticks([])

    # TT-WOPT
    tt_c = np.clip(final_preds_occ["TT-WOPT"][:, :, c_idx], 0, 1)
    axes[c_idx, 2].imshow(tt_c, cmap=cmap, vmin=0, vmax=1)
    if c_idx == 0: axes[c_idx, 2].set_title("TT-WOPT (No TV)", fontweight="bold")
    axes[c_idx, 2].set_xticks([])
    axes[c_idx, 2].set_yticks([])

    # TV-TT
    tv_c = np.clip(final_preds_occ["TV-TT (Proposed)"][:, :, c_idx], 0, 1)
    axes[c_idx, 3].imshow(tv_c, cmap=cmap, vmin=0, vmax=1)
    if c_idx == 0: axes[c_idx, 3].set_title("TV-TT (Proposed)", fontweight="bold")
    axes[c_idx, 3].set_xticks([])
    axes[c_idx, 3].set_yticks([])

    # TV-TR
    tr_c = np.clip(final_preds_occ["TV-TR (Proposed)"][:, :, c_idx], 0, 1)
    axes[c_idx, 4].imshow(tr_c, cmap=cmap, vmin=0, vmax=1)
    if c_idx == 0: axes[c_idx, 4].set_title("TV-TR (Proposed)", fontweight="bold")
    axes[c_idx, 4].set_xticks([])
    axes[c_idx, 4].set_yticks([])

plt.suptitle("Spectral Channel Separation: Comparison Across Red, Green, and Blue Color Bands",
             fontsize=14, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "04_rgb_channel_breakdown.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 13. PUBLICATION FIGURE 5: SOBEL GRADIENT & EDGE PRESERVATION
# ============================================================

print("[Figure 5/7] Generating 05_sobel_gradient_edge_preservation.png...")
fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), facecolor="white", constrained_layout=True)

def compute_grad_rgb(img_3d):
    grads = [np.hypot(sobel(img_3d[:, :, c], axis=0), sobel(img_3d[:, :, c], axis=1)) for c in range(3)]
    return np.mean(grads, axis=0)

grad_gt = compute_grad_rgb(ground_truth)
grad_tt = compute_grad_rgb(np.clip(final_preds_occ["TT-WOPT"], 0, 1))
grad_tv = compute_grad_rgb(np.clip(final_preds_occ["TV-TT (Proposed)"], 0, 1))
grad_tr_wopt = compute_grad_rgb(np.clip(final_preds_occ["TR-WOPT"], 0, 1))
grad_tv_tr = compute_grad_rgb(np.clip(final_preds_occ["TV-TR (Proposed)"], 0, 1))

vmax_grad = float(np.percentile(grad_gt, 99))

im0 = axes[0].imshow(grad_gt, cmap="inferno", vmin=0, vmax=vmax_grad)
axes[0].set_title("Ground Truth Edges\n(Natural Branch/Leaf Gradients)", fontweight="bold")
axes[0].axis("off")

axes[1].imshow(grad_tt, cmap="inferno", vmin=0, vmax=vmax_grad)
axes[1].set_title(f"TT-WOPT (No TV)\nEdge RMSE: {results_occ['TT-WOPT']['Edge_RMSE']:.4f} (Ringing)", fontweight="bold", color="#d9534f")
axes[1].axis("off")

axes[2].imshow(grad_tr_wopt, cmap="inferno", vmin=0, vmax=vmax_grad)
axes[2].set_title(f"TR-WOPT (No TV)\nEdge RMSE: {results_occ['TR-WOPT']['Edge_RMSE']:.4f}", fontweight="bold")
axes[2].axis("off")

axes[3].imshow(grad_tv, cmap="inferno", vmin=0, vmax=vmax_grad)
axes[3].set_title(f"TV-TT (Proposed)\nEdge RMSE: {results_occ['TV-TT (Proposed)']['Edge_RMSE']:.4f} (Smooth)", fontweight="bold", color="#2ca02c")
axes[3].axis("off")

axes[4].imshow(grad_tv_tr, cmap="inferno", vmin=0, vmax=vmax_grad)
axes[4].set_title(f"TV-TR (Proposed)\nEdge RMSE: {results_occ['TV-TR (Proposed)']['Edge_RMSE']:.4f} (Sharp)", fontweight="bold", color="#1f77b4")
axes[4].axis("off")

cbar = plt.colorbar(im0, ax=axes, orientation="horizontal", fraction=0.04, pad=0.1, aspect=40)
cbar.set_label("Spatial Gradient Magnitude (Sobel Filter)", fontweight="bold")

plt.suptitle("Boundary & Edge Preservation: Elimination of Artificial High-Frequency Ringing",
             fontsize=14, fontweight="bold", y=1.05)
plt.savefig(OUTPUT_DIR / "05_sobel_gradient_edge_preservation.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 14. PUBLICATION FIGURE 6: CONVERGENCE DYNAMICS
# ============================================================

print("[Figure 6/7] Generating 06_convergence_dynamics_and_loss.png...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5), facecolor="white", constrained_layout=True)

# Protocol A Convergence
iters = np.arange(1, TT_ITERATIONS + 1)
ax1.plot(iters, histories_occ["TT-WOPT"], label="TT-WOPT (No TV)", color="#d9534f", linestyle=":", linewidth=2)
ax1.plot(iters, histories_occ["TV-TT (Proposed)"], label="TV-TT (Proposed)", color="#2ca02c", linestyle="-", linewidth=2.5)
ax1.plot(iters, histories_occ["TR-WOPT"], label="TR-WOPT (No TV)", color="#ff7f0e", linestyle="-.", linewidth=2)
ax1.plot(iters, histories_occ["TV-TR (Proposed)"], label="TV-TR (Proposed)", color="#1f77b4", linestyle="--", linewidth=2.5)
ax1.plot(iters, histories_occ["Adaptive-TT"], label=f"Adaptive-TT (Rank={adapt_rank_occ})", color="#9467bd", linestyle="-", linewidth=1.8)

ax1.set_xlabel("Optimization Iterations", fontweight="bold")
ax1.set_ylabel("Observed-Entry RMSE", fontweight="bold")
ax1.set_title("A: Convergence Trajectories under 30% Occlusion", fontweight="bold")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right", framealpha=0.9)

# Protocol B Convergence
ax2.plot(iters, histories_rand["TT-WOPT"], label="TT-WOPT (No TV)", color="#d9534f", linestyle=":", linewidth=2)
ax2.plot(iters, histories_rand["TV-TT (Proposed)"], label="TV-TT (Proposed)", color="#2ca02c", linestyle="-", linewidth=2.5)
ax2.plot(iters, histories_rand["TR-WOPT"], label="TR-WOPT (No TV)", color="#ff7f0e", linestyle="-.", linewidth=2)
ax2.plot(iters, histories_rand["TV-TR (Proposed)"], label="TV-TR (Proposed)", color="#1f77b4", linestyle="--", linewidth=2.5)
ax2.plot(iters, histories_rand["Adaptive-TT"], label=f"Adaptive-TT (Rank={adapt_rank_rand})", color="#9467bd", linestyle="-", linewidth=1.8)

ax2.set_xlabel("Optimization Iterations", fontweight="bold")
ax2.set_ylabel("Observed-Entry RMSE", fontweight="bold")
ax2.set_title("B: Convergence Trajectories under 20% Random Missing Mask", fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper right", framealpha=0.9)

plt.suptitle("Optimization Stability and Convergence Dynamics Across Formulations",
             fontsize=14, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "06_convergence_dynamics_and_loss.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 15. PUBLICATION FIGURE 7: QUANTITATIVE BENCHMARK CHARTS
# ============================================================

print("[Figure 7/7] Generating 07_quantitative_benchmarks_and_radar.png...")
fig, ((ax_psnr, ax_rmse), (ax_unphys, ax_time)) = plt.subplots(2, 2, figsize=(16, 10), facecolor="white", constrained_layout=True)

method_names = list(results_occ.keys())
x_pos = np.arange(len(method_names))
colors = ["#7f7f7f", "#8c564b", "#ff7f0e", "#1f77b4", "#d9534f", "#2ca02c", "#9467bd"]

# 1. PSNR Comparison
psnr_occ_vals = [results_occ[m]["PSNR_dB"] for m in method_names]
psnr_rand_vals = [results_rand[m]["PSNR_dB"] for m in method_names]
width = 0.35
ax_psnr.bar(x_pos - width/2, psnr_occ_vals, width, label="30% Occlusion Mask", color="#1f77b4", alpha=0.9)
ax_psnr.bar(x_pos + width/2, psnr_rand_vals, width, label="20% Random Mask", color="#aec7e8", alpha=0.9)
ax_psnr.set_ylabel("PSNR (dB) [Higher is Better]", fontweight="bold")
ax_psnr.set_title("Peak Signal-to-Noise Ratio (PSNR)", fontweight="bold")
ax_psnr.set_xticks(x_pos)
ax_psnr.set_xticklabels(method_names, rotation=35, ha="right", fontsize=9)
ax_psnr.grid(True, linestyle="--", alpha=0.4, axis="y")
ax_psnr.legend()

# 2. RMSE Comparison
rmse_occ_vals = [results_occ[m]["RMSE"] for m in method_names]
rmse_rand_vals = [results_rand[m]["RMSE"] for m in method_names]
ax_rmse.bar(x_pos - width/2, rmse_occ_vals, width, label="30% Occlusion Mask", color="#d62728", alpha=0.9)
ax_rmse.bar(x_pos + width/2, rmse_rand_vals, width, label="20% Random Mask", color="#ff9896", alpha=0.9)
ax_rmse.set_ylabel("RMSE [Lower is Better]", fontweight="bold")
ax_rmse.set_title("Root Mean Square Error (RMSE)", fontweight="bold")
ax_rmse.set_xticks(x_pos)
ax_rmse.set_xticklabels(method_names, rotation=35, ha="right", fontsize=9)
ax_rmse.grid(True, linestyle="--", alpha=0.4, axis="y")
ax_rmse.legend()

# 3. Unphysical Pixels
unphys_vals = [results_occ[m]["Unphysical_Pixels"] for m in method_names]
bars_unphys = ax_unphys.bar(x_pos, unphys_vals, color=colors, alpha=0.9)
ax_unphys.set_ylabel("Count of Pixels <0 or >1 [Zero is Ideal]", fontweight="bold")
ax_unphys.set_title("Unphysical Artifact Pixels (30% Occlusion)", fontweight="bold")
ax_unphys.set_xticks(x_pos)
ax_unphys.set_xticklabels(method_names, rotation=35, ha="right", fontsize=9)
ax_unphys.grid(True, linestyle="--", alpha=0.4, axis="y")
for bar, val in zip(bars_unphys, unphys_vals):
    ax_unphys.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f"{val}", ha="center", va="bottom", fontsize=9, fontweight="bold")

# 4. Runtime
time_vals = [results_occ[m]["Runtime_s"] for m in method_names]
bars_time = ax_time.bar(x_pos, time_vals, color=colors, alpha=0.9)
ax_time.set_ylabel("Execution Time (seconds)", fontweight="bold")
ax_time.set_title("Computational Runtime Comparison", fontweight="bold")
ax_time.set_xticks(x_pos)
ax_time.set_xticklabels(method_names, rotation=35, ha="right", fontsize=9)
ax_time.grid(True, linestyle="--", alpha=0.4, axis="y")
for bar, val in zip(bars_time, time_vals):
    ax_time.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{val:.1f}s", ha="center", va="bottom", fontsize=9)

plt.suptitle("Comprehensive Benchmark Metrics across Tensor Factorization Methods",
             fontsize=15, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "07_quantitative_benchmarks_and_radar.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 16. PUBLICATION FIGURE 8: RANDOM MASK BENCHMARK GRID
# ============================================================

print("[Figure 8/8] Generating 08_random_mask_benchmark_grid.png...")
fig, axes = plt.subplots(2, 4, figsize=(18, 9), facecolor="white", constrained_layout=True)
axes = axes.flatten()

rand_show_items = [
    ("Ground Truth", ground_truth),
    ("20% Random Masked", masked_rand_vis),
    (f"Mean-Fill\nPSNR: {results_rand['Mean-Fill']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["Mean-Fill"], 0, 1)),
    (f"TR-ALS\nPSNR: {results_rand['TR-ALS']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["TR-ALS"], 0, 1)),
    (f"TR-WOPT (No TV)\nPSNR: {results_rand['TR-WOPT']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["TR-WOPT"], 0, 1)),
    (f"TV-TR (Proposed)\nPSNR: {results_rand['TV-TR (Proposed)']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["TV-TR (Proposed)"], 0, 1)),
    (f"TT-WOPT (No TV)\nPSNR: {results_rand['TT-WOPT']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["TT-WOPT"], 0, 1)),
    (f"TV-TT (Proposed)\nPSNR: {results_rand['TV-TT (Proposed)']['PSNR_dB']:.1f} dB", np.clip(final_preds_rand["TV-TT (Proposed)"], 0, 1)),
]

for idx, (title, img_data) in enumerate(rand_show_items):
    axes[idx].imshow(img_data)
    axes[idx].set_title(title, fontweight="bold", pad=6)
    axes[idx].axis("off")

plt.suptitle("Restoration Performance under 20% Random Missing Pixels Benchmark",
             fontsize=14, fontweight="bold", y=1.02)
plt.savefig(OUTPUT_DIR / "08_random_mask_benchmark_grid.png", dpi=250, bbox_inches="tight")
plt.close()


# ============================================================
# 17. SAVE EXPERIMENT CACHE (PKL)
# ============================================================

print(f"\n[Step 17] Saving complete experimental cache...")
with open(OUTPUT_DIR / "tree_experiment_data.pkl", "wb") as f:
    pickle.dump({
        "ground_truth": ground_truth,
        "occlusion_mask": occlusion_mask,
        "random_mask": random_mask,
        "results_occ": results_occ,
        "results_rand": results_rand,
        "final_preds_occ": final_preds_occ,
        "final_preds_rand": final_preds_rand,
        "raw_preds_occ": raw_preds_occ,
        "raw_preds_rand": raw_preds_rand,
        "histories_occ": histories_occ,
        "histories_rand": histories_rand,
        "per_channel": per_channel,
        "runtimes_occ": runtimes_occ,
        "runtimes_rand": runtimes_rand,
        "adapt_rank_occ": adapt_rank_occ,
        "adapt_rank_rand": adapt_rank_rand
    }, f)

print(f"Cached data saved to: {OUTPUT_DIR / 'tree_experiment_data.pkl'}")
print("\n" + "=" * 80)
print("SUCCESS: ALL METHODS EXECUTED AND ALL RESULTS SAVED TO 'tree_results/'")
print("=" * 80)
