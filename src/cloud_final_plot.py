"""
TV-TT Cloud Mask -- Final Presentation Figure
==============================================
One figure, clearly showing the novelty of spatial TV regularization.

Layout (3 rows x 4 cols):
  Row 0: Ground Truth | Cloud-Masked Input | TT-WOPT | TV-TT   (B04 Red band)
  Row 1: [blank]       | Cloud mask         | Error map (TT) | Error map (TV)
  Row 2: Spatial gradient map (TT) | Spatial gradient map (TV) | 
         Gradient bar chart | Metric summary bar chart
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
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "future_work"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------
# Load data
# ----------------------------------------------------------------
CACHE_PATH = OUTPUT_DIR / "cloud_data_best.pkl"
if not CACHE_PATH.exists():
    raise FileNotFoundError(
        f"Missing {CACHE_PATH}. Run 'python src/future_work.py' first to generate the cloud experiment cache."
    )

with open(CACHE_PATH, "rb") as f:
    d = pickle.load(f)

norm             = d["norm"]
cloud_mask       = d["cloud_mask"]
cloud_incomplete = d["cloud_incomplete"]
tt_final         = d["tt_final"]
tv_final         = d["tv_final"]
tt_hist          = d["tt_hist"]
tv_hist          = d["tv_hist"]
m_tt             = d["m_tt"]
m_tv             = d["m_tv"]

spatial = cloud_mask[:, :, 0]   # (64,64) True = missing
BAND    = 2                     # B04 Red -- most visually clear

C_TT  = "#e74c3c"   # red  for TT-WOPT
C_TV  = "#2ecc71"   # green for TV-TT
C_GT  = "#3498db"   # blue for ground truth annotations


def add_rect(ax, mask, color="white", lw=2):
    """Draw bounding rect around masked region."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1 = rows.min(), rows.max()
    c0, c1 = cols.min(), cols.max()
    rect = mpatches.Rectangle(
        (c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
        lw=lw, edgecolor=color, facecolor="none"
    )
    ax.add_patch(rect)


def mean_grad_in_mask(img_2d, mask):
    gx = np.gradient(img_2d, axis=1)
    gy = np.gradient(img_2d, axis=0)
    return float(np.hypot(gx, gy)[mask].mean())


# ================================================================
# FIGURE: 3-row layout
# ================================================================
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor("#f5f5f5")

outer = GridSpec(3, 1, figure=fig, hspace=0.38,
                 top=0.93, bottom=0.06, left=0.04, right=0.97)

# ----------------------------------------------------------------
# ROW 0: Images (4 panels)
# ----------------------------------------------------------------
row0 = outer[0].subgridspec(1, 4, wspace=0.08)

cmap_band = plt.get_cmap("viridis").copy()
cmap_band.set_bad(color="#dddddd")
cmap_err  = plt.get_cmap("Reds")

# Panel 0-0: Ground Truth (B04)
ax00 = fig.add_subplot(row0[0])
im00 = ax00.imshow(norm[:,:,BAND], cmap=cmap_band, vmin=0, vmax=1, interpolation="nearest")
add_rect(ax00, spatial, color="cyan", lw=2)
ax00.set_title("Ground Truth (B04)", fontsize=12, fontweight="bold", color="#222222")
ax00.axis("off")
fig.colorbar(im00, ax=ax00, fraction=0.046, pad=0.03)
ax00.text(0.5, -0.07, "Reference image", transform=ax00.transAxes,
          ha="center", fontsize=9, color="grey", style="italic")

# Panel 0-1: Cloud-Masked Input
masked_b04 = np.ma.masked_where(spatial, norm[:,:,BAND])
ax01 = fig.add_subplot(row0[1])
im01 = ax01.imshow(masked_b04, cmap=cmap_band, vmin=0, vmax=1, interpolation="nearest")
add_rect(ax01, spatial, color="cyan", lw=2)
ax01.set_title("Cloud-Masked Input (30%)", fontsize=12, fontweight="bold", color="#222222")
ax01.axis("off")
fig.colorbar(im01, ax=ax01, fraction=0.046, pad=0.03)
ax01.text(0.5, -0.07, "Cyan box = cloud region (pixels hidden)", transform=ax01.transAxes,
          ha="center", fontsize=9, color="grey", style="italic")

# Panel 0-2: TT-WOPT
ax02 = fig.add_subplot(row0[2])
im02 = ax02.imshow(tt_final[:,:,BAND], cmap=cmap_band, vmin=0, vmax=1, interpolation="nearest")
add_rect(ax02, spatial, color=C_TT, lw=2)
ax02.set_title("TT-WOPT Recovery\n(No Spatial Regularization)", fontsize=12,
               fontweight="bold", color=C_TT)
ax02.axis("off")
fig.colorbar(im02, ax=ax02, fraction=0.046, pad=0.03)
ax02.text(0.5, -0.07,
          f"PSNR = {m_tt['PSNR_dB']:.2f} dB   RMSE = {m_tt['RMSE']:.4f}",
          transform=ax02.transAxes, ha="center", fontsize=10,
          color=C_TT, fontweight="bold")

# Panel 0-3: TV-TT
ax03 = fig.add_subplot(row0[3])
im03 = ax03.imshow(tv_final[:,:,BAND], cmap=cmap_band, vmin=0, vmax=1, interpolation="nearest")
add_rect(ax03, spatial, color=C_TV, lw=2)
ax03.set_title("TV-TT Recovery\n(With Spatial TV Regularization)", fontsize=12,
               fontweight="bold", color=C_TV)
ax03.axis("off")
fig.colorbar(im03, ax=ax03, fraction=0.046, pad=0.03)
ax03.text(0.5, -0.07,
          f"PSNR = {m_tv['PSNR_dB']:.2f} dB   RMSE = {m_tv['RMSE']:.4f}",
          transform=ax03.transAxes, ha="center", fontsize=10,
          color=C_TV, fontweight="bold")

# ----------------------------------------------------------------
# ROW 1: Error maps inside cloud region + gradient maps
# ----------------------------------------------------------------
row1 = outer[1].subgridspec(1, 4, wspace=0.08)

err_tt = np.where(spatial, np.abs(tt_final[:,:,BAND] - norm[:,:,BAND]), np.nan)
err_tv = np.where(spatial, np.abs(tv_final[:,:,BAND] - norm[:,:,BAND]), np.nan)
vmax_err = max(np.nanmax(err_tt), np.nanmax(err_tv))

gx_tt = np.gradient(tt_final[:,:,BAND], axis=1)
gy_tt = np.gradient(tt_final[:,:,BAND], axis=0)
grad_tt = np.hypot(gx_tt, gy_tt)

gx_tv = np.gradient(tv_final[:,:,BAND], axis=1)
gy_tv = np.gradient(tv_final[:,:,BAND], axis=0)
grad_tv = np.hypot(gx_tv, gy_tv)

vmax_grad = max(grad_tt.max(), grad_tv.max())

# Gradient only inside cloud region for comparison
grad_tt_cloud = np.where(spatial, grad_tt, np.nan)
grad_tv_cloud = np.where(spatial, grad_tv, np.nan)

# 1-0: Error map TT-WOPT
ax10 = fig.add_subplot(row1[0])
im10 = ax10.imshow(err_tt, cmap=cmap_err, vmin=0, vmax=vmax_err, interpolation="nearest")
add_rect(ax10, spatial, color="black", lw=1.5)
ax10.set_title("Error in Cloud Region\nTT-WOPT  |err| (B04)", fontsize=12,
               fontweight="bold", color=C_TT)
ax10.axis("off")
cb10 = fig.colorbar(im10, ax=ax10, fraction=0.046, pad=0.03)
cb10.set_label("|Error|", fontsize=8)
ax10.text(0.5, -0.07,
          f"Mean error in cloud: {float(np.nanmean(err_tt)):.4f}",
          transform=ax10.transAxes, ha="center", fontsize=10,
          color=C_TT, fontweight="bold")

# 1-1: Error map TV-TT
ax11 = fig.add_subplot(row1[1])
im11 = ax11.imshow(err_tv, cmap=cmap_err, vmin=0, vmax=vmax_err, interpolation="nearest")
add_rect(ax11, spatial, color="black", lw=1.5)
ax11.set_title("Error in Cloud Region\nTV-TT  |err| (B04)", fontsize=12,
               fontweight="bold", color=C_TV)
ax11.axis("off")
cb11 = fig.colorbar(im11, ax=ax11, fraction=0.046, pad=0.03)
cb11.set_label("|Error|", fontsize=8)
ax11.text(0.5, -0.07,
          f"Mean error in cloud: {float(np.nanmean(err_tv)):.4f}",
          transform=ax11.transAxes, ha="center", fontsize=10,
          color=C_TV, fontweight="bold")

# 1-2: Spatial gradient TT-WOPT
ax12 = fig.add_subplot(row1[2])
im12 = ax12.imshow(grad_tt, cmap="hot", vmin=0, vmax=vmax_grad, interpolation="nearest")
add_rect(ax12, spatial, color="cyan", lw=2)
ax12.set_title("Spatial Gradient Map\nTT-WOPT (B04)", fontsize=12,
               fontweight="bold", color=C_TT)
ax12.axis("off")
cb12 = fig.colorbar(im12, ax=ax12, fraction=0.046, pad=0.03)
cb12.set_label("Gradient mag.", fontsize=8)
mg_tt = mean_grad_in_mask(tt_final[:,:,BAND], spatial)
ax12.text(0.5, -0.07,
          f"Mean gradient (cloud): {mg_tt:.4f}  <- NOISY",
          transform=ax12.transAxes, ha="center", fontsize=9.5,
          color=C_TT, fontweight="bold")

# 1-3: Spatial gradient TV-TT
ax13 = fig.add_subplot(row1[3])
im13 = ax13.imshow(grad_tv, cmap="hot", vmin=0, vmax=vmax_grad, interpolation="nearest")
add_rect(ax13, spatial, color="cyan", lw=2)
ax13.set_title("Spatial Gradient Map\nTV-TT (B04)", fontsize=12,
               fontweight="bold", color=C_TV)
ax13.axis("off")
cb13 = fig.colorbar(im13, ax=ax13, fraction=0.046, pad=0.03)
cb13.set_label("Gradient mag.", fontsize=8)
mg_tv = mean_grad_in_mask(tv_final[:,:,BAND], spatial)
ax13.text(0.5, -0.07,
          f"Mean gradient (cloud): {mg_tv:.4f}  <- SMOOTH",
          transform=ax13.transAxes, ha="center", fontsize=9.5,
          color=C_TV, fontweight="bold")

# ----------------------------------------------------------------
# ROW 2: Quantitative charts (3 panels)
# ----------------------------------------------------------------
row2 = outer[2].subgridspec(1, 3, wspace=0.35)

# 2-0: Convergence curves
ax20 = fig.add_subplot(row2[0])
ax20.plot(range(1, len(tt_hist)+1), tt_hist, lw=2.5, color=C_TT, label="TT-WOPT (no TV)")
ax20.plot(range(1, len(tv_hist)+1), tv_hist, lw=2.5, color=C_TV, label=f"TV-TT (lam_tv=0.05)")
ax20.set_xlabel("Iteration", fontsize=11)
ax20.set_ylabel("Observed RMSE", fontsize=11)
ax20.set_title("Convergence Curve\n(Cloud Mask Experiment)", fontsize=11, fontweight="bold")
ax20.legend(fontsize=10, framealpha=0.9)
ax20.grid(True, linestyle="--", alpha=0.4)
ax20.spines["top"].set_visible(False)
ax20.spines["right"].set_visible(False)

# 2-1: PSNR + RMSE bar comparison
ax21 = fig.add_subplot(row2[1])
methods  = ["TT-WOPT\n(no TV)", "TV-TT\n(lam=0.05)"]
psnr_vals = [m_tt["PSNR_dB"], m_tv["PSNR_dB"]]
bars_p = ax21.bar(methods, psnr_vals, color=[C_TT, C_TV],
                  edgecolor="white", linewidth=1, width=0.45)
for bar, val in zip(bars_p, psnr_vals):
    ax21.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.15,
              f"{val:.2f} dB", ha="center", va="bottom",
              fontsize=13, fontweight="bold")
ax21.set_ylabel("PSNR dB  (higher is better)", fontsize=11)
ax21.set_title("PSNR on Cloud Region\n(Contiguous 30% mask)", fontsize=11, fontweight="bold")
delta = m_tv["PSNR_dB"] - m_tt["PSNR_dB"]
ax21.text(0.5, 0.97,
          f"+{delta:.2f} dB improvement from TV",
          transform=ax21.transAxes, ha="center", va="top",
          fontsize=10, color=C_TV, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                    edgecolor=C_TV, alpha=0.9))
ax21.set_ylim(0, max(psnr_vals) * 1.35)
ax21.grid(axis="y", linestyle="--", alpha=0.4)
ax21.spines["top"].set_visible(False)
ax21.spines["right"].set_visible(False)

# 2-2: Spatial gradient bar (TV novelty: smoothness)
ax22 = fig.add_subplot(row2[2])
grad_vals = [mg_tt, mg_tv]
bars_g = ax22.bar(methods, grad_vals, color=[C_TT, C_TV],
                  edgecolor="white", linewidth=1, width=0.45)
for bar, val in zip(bars_g, grad_vals):
    ax22.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.001,
              f"{val:.4f}", ha="center", va="bottom",
              fontsize=13, fontweight="bold")
ax22.set_ylabel("Mean Spatial Gradient\n(lower = smoother)", fontsize=11)
ax22.set_title("Smoothness of Recovery\nin Cloud Region (B04)", fontsize=11, fontweight="bold")
pct = (mg_tt - mg_tv) / mg_tt * 100
ax22.text(0.5, 0.97,
          f"{pct:.0f}% smoother with TV",
          transform=ax22.transAxes, ha="center", va="top",
          fontsize=10, color=C_TV, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                    edgecolor=C_TV, alpha=0.9))
ax22.set_ylim(0, max(grad_vals) * 1.35)
ax22.grid(axis="y", linestyle="--", alpha=0.4)
ax22.spines["top"].set_visible(False)
ax22.spines["right"].set_visible(False)

# ----------------------------------------------------------------
# Big title
# ----------------------------------------------------------------
fig.suptitle(
    "Spatial Regularization: TV-TT vs TT-WOPT  --  Contiguous Cloud-Mask Experiment\n"
    "Sentinel-2 B04 (Red), 64x64 patch, 30% cloud coverage, lambda_tv = 0.05",
    fontsize=14, fontweight="bold", color="#111111", y=0.97
)

fig.savefig(OUTPUT_DIR / "cloud_spatial_regularization_FINAL.png",
            dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print("Saved: cloud_spatial_regularization_FINAL.png")
print("DONE.")
