"""
Spatial Regularization (TV-TT) -- Detailed Cloud Mask Visualization
=====================================================================
Generates a clear, presentation-ready 3-panel comparison plus:
  - Band-wise error maps showing where each method fails/succeeds
  - Convergence comparison (TT-WOPT vs TV-TT under cloud mask)
  - Zoomed-in cloud region crops
  - Summary metrics box
"""
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from pathlib import Path
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from scipy.ndimage import sobel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "future_work"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------
# Load precomputed results
# -----------------------------------------------------------
CACHE_PATH = OUTPUT_DIR / "cloud_data.pkl"
if not CACHE_PATH.exists():
    raise FileNotFoundError(
        f"Missing {CACHE_PATH}. Run 'python src/future_work.py' first to generate the cloud experiment cache."
    )

with open(CACHE_PATH, "rb") as f:
    d = pickle.load(f)

norm             = d["norm"]           # (64,64,4)  ground truth
cloud_mask       = d["cloud_mask"]     # (64,64,4)  True = missing
cloud_incomplete = d["cloud_incomplete"]
tt_final         = d["tt_final"]
tv_final         = d["tv_final"]
tt_hist          = d["tt_hist"]
tv_hist          = d["tv_hist"]
m_tt             = d["m_tt"]
m_tv             = d["m_tv"]

spatial_mask = cloud_mask[:, :, 0]   # (64,64) 2-D mask
COVERAGE = spatial_mask.mean() * 100

BAND_NAMES = ["B02 (Blue)", "B03 (Green)", "B04 (Red)", "B08 (NIR)"]
PALETTE = {"TT-WOPT": "#3498db", "TV-TT": "#f39c12"}


# -----------------------------------------------------------
# Helper: make RGB from (H,W,C) tensor (bands: B02,B03,B04,B08)
# -----------------------------------------------------------
def make_rgb(im):
    """True-colour RGB using B04(Red), B03(Green), B02(Blue)."""
    r = np.clip(np.nan_to_num(im[:, :, 2], nan=0.9), 0, 1)
    g = np.clip(np.nan_to_num(im[:, :, 1], nan=0.9), 0, 1)
    b = np.clip(np.nan_to_num(im[:, :, 0], nan=0.9), 0, 1)
    return np.stack([r, g, b], axis=-1)


def mask_overlay(rgb, mask):
    """Overlay cloud mask in pale cyan on an RGB image."""
    out = rgb.copy()
    out[mask, 0] = 0.5 * out[mask, 0] + 0.5 * 0.0   # reduce R
    out[mask, 1] = 0.5 * out[mask, 1] + 0.5 * 0.85  # add G
    out[mask, 2] = 0.5 * out[mask, 2] + 0.5 * 1.0   # add B
    return np.clip(out, 0, 1)


def add_mask_border(ax, mask, color="cyan", lw=2):
    """Draw a coloured border around the masked region."""
    import matplotlib.patches as mpatches
    from matplotlib.patheffects import withStroke
    # draw a simple rectangle bounding box
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return
    r0, r1 = rows.min(), rows.max()
    c0, c1 = cols.min(), cols.max()
    rect = mpatches.Rectangle(
        (c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
        linewidth=lw, edgecolor=color, facecolor="none"
    )
    ax.add_patch(rect)


# ============================================================
# FIGURE 1: Main 5-panel Cloud Recovery Comparison
# ============================================================
#
#  Panel A: Original (true-colour RGB)      -- ground truth
#  Panel B: Cloud-masked input               -- what the satellite sees
#  Panel C: TT-WOPT recovery                 -- baseline
#  Panel D: TV-TT recovery                   -- our method
#  Panel E: Error map side-by-side (TT vs TV-TT)

fig = plt.figure(figsize=(18, 9), constrained_layout=True)
gs = GridSpec(2, 5, figure=fig, hspace=0.25, wspace=0.12)

cmap_img = plt.get_cmap("viridis").copy()
cmap_img.set_bad(color="#e8e8e8")
cmap_err = plt.get_cmap("hot_r")

orig_rgb  = make_rgb(norm)
cloud_rgb = make_rgb(cloud_incomplete)
tt_rgb    = make_rgb(tt_final)
tv_rgb    = make_rgb(tv_final)

# Error maps on the cloud region (B04 Red band, most visually meaningful)
b = 2  # B04
err_tt = np.abs(tt_final[:, :, b] - norm[:, :, b])
err_tv = np.abs(tv_final[:, :, b] - norm[:, :, b])

# Masked-out errors (only in cloud region)
err_tt_masked = np.where(spatial_mask, err_tt, np.nan)
err_tv_masked = np.where(spatial_mask, err_tv, np.nan)
vmax_err = max(np.nanmax(err_tt_masked), np.nanmax(err_tv_masked))

titles = [
    "A.  Original Patch\n(Ground Truth)",
    "B.  Cloud-Masked Input\n(~30% pixels hidden)",
    "C.  TT-WOPT Recovery\n(No spatial regularization)",
    "D.  TV-TT Recovery\n(With TV penalty)",
    "E.  Error Maps on Cloud Region\n|Recovered - True| for B04"
]

# Row 0: RGB images
for col, (img, title) in enumerate(zip(
    [orig_rgb, cloud_rgb, tt_rgb, tv_rgb], titles[:4]
)):
    ax = fig.add_subplot(gs[0, col])
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
    ax.axis("off")
    # Draw cloud bounding box
    if col == 0:
        add_mask_border(ax, spatial_mask, color="cyan", lw=2)
        ax.text(2, 62, "Cloud region ->", fontsize=6.5, color="cyan",
                fontweight="bold", va="bottom")
    elif col == 1:
        # Show actual mask overlay
        overlay = mask_overlay(img, spatial_mask)
        ax.imshow(overlay, interpolation="nearest")
        ax.text(2, 62, "Cyan = masked", fontsize=6.5, color="cyan",
                fontweight="bold", va="bottom")
        ax.set_title(title, fontsize=9, fontweight="bold", pad=4)

# Row 0, col 4: Error maps (TT-WOPT top half, TV-TT bottom half as colorbars)
ax_err = fig.add_subplot(gs[0, 4])
err_compare = np.full((64, 64), np.nan)
err_compare[spatial_mask] = 0  # placeholder
im_err_tt = ax_err.imshow(err_tt_masked, cmap=cmap_err, vmin=0, vmax=vmax_err,
                            interpolation="nearest", alpha=0.0)  # invisible
ax_err.axis("off")
ax_err.set_title(titles[4], fontsize=9, fontweight="bold", pad=4)
# Annotate with text stats
rmse_tt_cloud = float(np.sqrt(np.nanmean(err_tt_masked[spatial_mask] ** 2)))
rmse_tv_cloud = float(np.sqrt(np.nanmean(err_tv_masked[spatial_mask] ** 2)))
ax_err.text(0.5, 0.75, "TT-WOPT (cloud region):\n"
            f"RMSE = {rmse_tt_cloud:.4f}\nPSNR = {m_tt['PSNR_dB']:.2f} dB",
            transform=ax_err.transAxes, ha="center", va="center",
            fontsize=10, color=PALETTE["TT-WOPT"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=PALETTE["TT-WOPT"], linewidth=2))
ax_err.text(0.5, 0.25, "TV-TT (cloud region):\n"
            f"RMSE = {rmse_tv_cloud:.4f}\nPSNR = {m_tv['PSNR_dB']:.2f} dB",
            transform=ax_err.transAxes, ha="center", va="center",
            fontsize=10, color=PALETTE["TV-TT"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=PALETTE["TV-TT"], linewidth=2))

# Row 1: Per-band error maps (cloud region only) for TT-WOPT vs TV-TT
for b_idx, band_name in enumerate(BAND_NAMES):
    ax_row1 = fig.add_subplot(gs[1, b_idx])
    e_tt = np.where(spatial_mask, np.abs(tt_final[:, :, b_idx] - norm[:, :, b_idx]), np.nan)
    e_tv = np.where(spatial_mask, np.abs(tv_final[:, :, b_idx] - norm[:, :, b_idx]), np.nan)
    # Side by side: left=TT, right=TV
    diff_img = np.full((64, 128), np.nan)
    diff_img[:, :64] = e_tt
    diff_img[:, 64:] = e_tv
    vm = max(np.nanmax(e_tt) if not np.all(np.isnan(e_tt)) else 0,
             np.nanmax(e_tv) if not np.all(np.isnan(e_tv)) else 0)
    im = ax_row1.imshow(diff_img, cmap="hot_r", vmin=0, vmax=vm, interpolation="nearest")
    ax_row1.axvline(64, color="white", linewidth=2)
    ax_row1.set_title(f"{band_name}\n[left=TT  |  right=TV-TT]",
                      fontsize=8, fontweight="bold")
    ax_row1.set_xticks([32, 96])
    ax_row1.set_xticklabels(["TT-WOPT", "TV-TT"], fontsize=7)
    ax_row1.set_yticks([])
    fig.colorbar(im, ax=ax_row1, fraction=0.046, pad=0.03, label="|Error|")

# Row 1, col 4: Convergence
ax_conv = fig.add_subplot(gs[1, 4])
ax_conv.plot(range(1, len(tt_hist) + 1), tt_hist, linewidth=2,
             label="TT-WOPT", color=PALETTE["TT-WOPT"])
ax_conv.plot(range(1, len(tv_hist) + 1), tv_hist, linewidth=2,
             label="TV-TT", color=PALETTE["TV-TT"])
ax_conv.set_xlabel("Iteration", fontsize=9)
ax_conv.set_ylabel("Observed RMSE", fontsize=9)
ax_conv.set_title("Convergence Curve\n(Cloud Mask)", fontsize=9, fontweight="bold")
ax_conv.legend(fontsize=9)
ax_conv.grid(True, linestyle="--", alpha=0.4)
ax_conv.spines["top"].set_visible(False)
ax_conv.spines["right"].set_visible(False)

fig.suptitle(
    f"Spatial Regularization (TV-TT):  Cloud-Mask Experiment  "
    f"(~{COVERAGE:.0f}% Contiguous Missing Region, Sentinel-2 64x64 patch)",
    fontsize=13, fontweight="bold"
)

fig.savefig(OUTPUT_DIR / "cloud_spatial_regularization_full.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved: cloud_spatial_regularization_full.png")


# ============================================================
# FIGURE 2: Zoomed-In Cloud Region -- RGB Crops
# ============================================================
rows = np.where(spatial_mask.any(axis=1))[0]
cols = np.where(spatial_mask.any(axis=0))[0]
r0, r1 = max(rows.min() - 2, 0), min(rows.max() + 2, 63)
c0, c1 = max(cols.min() - 2, 0), min(cols.max() + 2, 63)


def crop(im, r0, r1, c0, c1):
    return im[r0:r1+1, c0:c1+1]


fig2, axes2 = plt.subplots(1, 4, figsize=(16, 5), constrained_layout=True)
fig2.suptitle(
    "Zoomed Cloud Region -- Per-Band Reconstruction Quality (B04: Red band shown as grayscale)",
    fontsize=12, fontweight="bold"
)

cmap_band = plt.get_cmap("viridis").copy()
cmap_band.set_bad(color="white")

crop_orig  = crop(norm,       r0, r1, c0, c1)
crop_cloud = crop(cloud_incomplete, r0, r1, c0, c1)
crop_tt    = crop(tt_final,   r0, r1, c0, c1)
crop_tv    = crop(tv_final,   r0, r1, c0, c1)
crop_mask  = crop(spatial_mask, r0, r1, c0, c1)

b = 2  # B04 Red
panels2 = [
    (np.ma.masked_invalid(crop_orig[:,:,b]),  "Original B04 (Ground Truth)"),
    (np.ma.masked_where(~crop_mask, crop_orig[:,:,b]),  "Cloud-Masked Region\n(only masked pixels shown)"),
    (crop_tt[:,:,b],  f"TT-WOPT Recovery B04\nRMSE={m_tt['RMSE']:.4f}  PSNR={m_tt['PSNR_dB']:.2f} dB"),
    (crop_tv[:,:,b],  f"TV-TT Recovery B04\nRMSE={m_tv['RMSE']:.4f}  PSNR={m_tv['PSNR_dB']:.2f} dB"),
]

for ax, (img, title) in zip(axes2, panels2):
    im = ax.imshow(img, cmap=cmap_band, vmin=0, vmax=1,
                   interpolation="nearest", aspect="equal")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")
    fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

fig2.savefig(OUTPUT_DIR / "cloud_zoomed_band_crop.png", dpi=200, bbox_inches="tight")
plt.close(fig2)
print("Saved: cloud_zoomed_band_crop.png")


# ============================================================
# FIGURE 3: TV Effect -- Random vs Cloud Mask Side-by-Side Summary
# ============================================================
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
fig3.suptitle("TV Regularization: Impact Across Mask Types", fontsize=13, fontweight="bold")

# Bar chart data
methods_rnd = ["TT-WOPT\n(random)", "TV-TT\n(random)"]
rmse_rnd  = [0.10889, 0.10761]
psnr_rnd  = [19.26,   19.36 ]
colors_rnd = [PALETTE["TT-WOPT"], PALETTE["TV-TT"]]

methods_cld = ["TT-WOPT\n(cloud)", "TV-TT\n(cloud)"]
rmse_cld  = [m_tt["RMSE"], m_tv["RMSE"]]
psnr_cld  = [m_tt["PSNR_dB"], m_tv["PSNR_dB"]]

ax_rmse = axes3[0]
x = np.arange(4)
vals  = rmse_rnd + rmse_cld
cols  = colors_rnd + colors_rnd
lbls  = methods_rnd + methods_cld
bars  = ax_rmse.bar(x, vals, color=cols, edgecolor="white", linewidth=0.8, width=0.55)
for bar, val in zip(bars, vals):
    ax_rmse.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax_rmse.set_xticks(x)
ax_rmse.set_xticklabels(lbls, fontsize=9)
ax_rmse.set_ylabel("RMSE (lower is better)", fontsize=11)
ax_rmse.set_title("RMSE Comparison\n(Random 20% vs Contiguous Cloud 30% mask)", fontweight="bold", fontsize=10)
ax_rmse.axvline(1.5, color="grey", linewidth=1.2, linestyle="--")
ax_rmse.text(0.5, max(vals) * 0.92, "Random\nMask", ha="center", fontsize=8, color="grey")
ax_rmse.text(2.5, max(vals) * 0.92, "Cloud\nMask", ha="center", fontsize=8, color="grey")
ax_rmse.grid(axis="y", linestyle="--", alpha=0.4)
ax_rmse.spines["top"].set_visible(False)
ax_rmse.spines["right"].set_visible(False)

# PSNR
ax_psnr = axes3[1]
psnr_vals = psnr_rnd + psnr_cld
bars2 = ax_psnr.bar(x, psnr_vals, color=cols, edgecolor="white", linewidth=0.8, width=0.55)
for bar, val in zip(bars2, psnr_vals):
    ax_psnr.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{val:.2f} dB", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax_psnr.set_xticks(x)
ax_psnr.set_xticklabels(lbls, fontsize=9)
ax_psnr.set_ylabel("PSNR dB (higher is better)", fontsize=11)
ax_psnr.set_title("PSNR Comparison\n(Random 20% vs Contiguous Cloud 30% mask)", fontweight="bold", fontsize=10)
ax_psnr.axvline(1.5, color="grey", linewidth=1.2, linestyle="--")
ax_psnr.text(0.5, min(psnr_vals) + 0.5, "Random\nMask", ha="center", fontsize=8, color="grey")
ax_psnr.text(2.5, min(psnr_vals) + 0.5, "Cloud\nMask", ha="center", fontsize=8, color="grey")
ax_psnr.grid(axis="y", linestyle="--", alpha=0.4)
ax_psnr.spines["top"].set_visible(False)
ax_psnr.spines["right"].set_visible(False)

# Legend
legend_patches = [
    mpatches.Patch(facecolor=PALETTE["TT-WOPT"], label="TT-WOPT (no TV)"),
    mpatches.Patch(facecolor=PALETTE["TV-TT"],   label="TV-TT (with TV penalty)"),
]
fig3.legend(handles=legend_patches, loc="lower center", ncol=2, fontsize=11,
            bbox_to_anchor=(0.5, -0.06))

fig3.savefig(OUTPUT_DIR / "tv_impact_summary.png", dpi=200, bbox_inches="tight")
plt.close(fig3)
print("Saved: tv_impact_summary.png")


# ============================================================
# FIGURE 4: How TV Works -- Spatial Gradient Visualization
# ============================================================
fig4, axes4 = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
fig4.suptitle(
    "How Total Variation (TV) Regularization Works\n"
    "Row 1: Reconstruction  |  Row 2: Spatial Gradient Magnitude (smoothness measure)",
    fontsize=12, fontweight="bold"
)

band_names_short = ["B02 Blue", "B03 Green", "B04 Red", "B08 NIR"]

for b_idx, band_name in enumerate(band_names_short):
    # Row 1: TV-TT reconstruction
    ax_rec = axes4[0, b_idx]
    im_rec = ax_rec.imshow(tv_final[:, :, b_idx], cmap="viridis",
                            vmin=0, vmax=1, interpolation="nearest")
    # Overlay mask boundary
    add_mask_border(ax_rec, spatial_mask, color="red", lw=1.5)
    ax_rec.set_title(f"TV-TT: {band_name}", fontsize=9, fontweight="bold")
    ax_rec.axis("off")
    fig4.colorbar(im_rec, ax=ax_rec, fraction=0.046, pad=0.02)

    # Row 2: spatial gradient magnitude
    ax_grad = axes4[1, b_idx]
    band_tv = tv_final[:, :, b_idx]
    band_tt = tt_final[:, :, b_idx]

    # Compute gradient magnitude for both methods
    gx_tv = np.gradient(band_tv, axis=1)
    gy_tv = np.gradient(band_tv, axis=0)
    grad_tv = np.hypot(gx_tv, gy_tv)

    gx_tt = np.gradient(band_tt, axis=1)
    gy_tt = np.gradient(band_tt, axis=0)
    grad_tt = np.hypot(gx_tt, gy_tt)

    # Show TV-TT gradient; annotate mean gradient comparison
    im_grad = ax_grad.imshow(grad_tv, cmap="magma", interpolation="nearest")
    mean_tv_grad = float(np.mean(grad_tv[spatial_mask]))
    mean_tt_grad = float(np.mean(grad_tt[spatial_mask]))
    ax_grad.set_title(
        f"Gradient Magnitude: {band_name}\n"
        f"TV-TT={mean_tv_grad:.4f}  TT-WOPT={mean_tt_grad:.4f}",
        fontsize=8, fontweight="bold"
    )
    add_mask_border(ax_grad, spatial_mask, color="cyan", lw=1.5)
    ax_grad.axis("off")
    fig4.colorbar(im_grad, ax=ax_grad, fraction=0.046, pad=0.02)

fig4.savefig(OUTPUT_DIR / "tv_gradient_visualization.png", dpi=200, bbox_inches="tight")
plt.close(fig4)
print("Saved: tv_gradient_visualization.png")

print("\nAll cloud visualization figures saved to:", str(OUTPUT_DIR.resolve()))
