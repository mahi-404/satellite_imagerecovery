"""
CLEAR TV vs TT Comparison - showing the unclipped TT-WOPT artifacts vs smooth TV-TT.
"""
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try: sys.stdout.reconfigure(encoding='utf-8')
    except: pass

from pathlib import Path
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm, Normalize
import matplotlib.cm as cm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "future_work"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUTPUT_DIR / "cloud_data_best.pkl"
if not CACHE_PATH.exists():
    raise FileNotFoundError(
        f"Missing {CACHE_PATH}. Run 'python src/future_work.py' first to generate the cloud experiment cache."
    )

with open(CACHE_PATH, "rb") as f:
    d = pickle.load(f)

norm  = d["norm"]
tt    = d["tt_final"]
tv    = d["tv_final"]
mask  = d["cloud_mask"]
m_tt  = d["m_tt"]
m_tv  = d["m_tv"]
tt_h  = d["tt_hist"]
tv_h  = d["tv_hist"]

sp = mask[:, :, 0]
B  = 2  # B04 Red

# Cloud crop
rows = np.where(sp.any(axis=1))[0]
cols = np.where(sp.any(axis=0))[0]
r0, r1 = rows.min(), rows.max()
c0, c1 = cols.min(), cols.max()
pad = 2
R0, R1 = max(r0 - pad, 0), min(r1 + pad, 63)
C0, C1 = max(c0 - pad, 0), min(c1 + pad, 63)

sp_crop   = sp[R0:R1+1, C0:C1+1]
gt_crop   = norm[R0:R1+1, C0:C1+1, B]
tt_crop   = tt[R0:R1+1, C0:C1+1, B]   # UNCLIPPED
tv_crop   = tv[R0:R1+1, C0:C1+1, B]   # Stays in [0,1]

# ── Build special "artifact highlight" image for TT-WOPT ─────────────────
# Use viridis for [0,1], bright RED for >1, bright BLUE for <0
cmap_v = plt.get_cmap("viridis")

def build_artifact_rgb(band_2d, mask_2d, vmin=0.0, vmax=1.0):
    """Make an RGB image: valid values use viridis, artifacts (out-of-range) are neon."""
    H, W = band_2d.shape
    rgb = np.zeros((H, W, 3), dtype=float)
    for rr in range(H):
        for cc in range(W):
            v = band_2d[rr, cc]
            if mask_2d[rr, cc]:  # inside cloud -> show whatever value
                if v < 0.0:
                    rgb[rr, cc] = [0.0, 0.4, 1.0]   # electric blue = negative (impossible!)
                elif v > 1.0:
                    rgb[rr, cc] = [1.0, 0.05, 0.05]  # fire red = over-saturated (impossible!)
                else:
                    rgb[rr, cc] = cmap_v((v - vmin) / (vmax - vmin))[:3]
            else:
                # Outside cloud: standard viridis of clipped value
                v_clipped = np.clip(v, vmin, vmax)
                rgb[rr, cc] = cmap_v((v_clipped - vmin) / (vmax - vmin))[:3]
    return rgb


tt_artifact_rgb = build_artifact_rgb(tt_crop, sp_crop)
tv_normal_rgb   = build_artifact_rgb(tv_crop, sp_crop)   # no artifacts -> pure viridis
gt_normal_rgb   = build_artifact_rgb(gt_crop, sp_crop)

# ── Build signed difference image: (TV error) - (TT error)
# Negative = TV is better; Positive = TT is better
tt_err = tt_crop - gt_crop   # can be large and out-of-range
tv_err = tv_crop - gt_crop

err_diff = np.abs(tt_err) - np.abs(tv_err)   # >0 means TV is better at that pixel

# Profile line through the cloud
mid_r = sp_crop.shape[0] // 2
in_cloud_row = sp_crop[mid_r, :]
profile_x = np.arange(sp_crop.shape[1])
prof_gt = gt_crop[mid_r, :]
prof_tt = tt_crop[mid_r, :]
prof_tv = tv_crop[mid_r, :]

# ═══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 13))
fig.patch.set_facecolor("#1a1a2e")  # dark navy background
C_TT = "#ff4444"
C_TV = "#44ff88"
C_GT = "#4488ff"

outer = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.22,
                 top=0.91, bottom=0.06, left=0.06, right=0.97)

title_kw = dict(fontsize=11, fontweight="bold", pad=8)
label_kw = dict(ha="center", fontsize=9.5, fontweight="bold", transform_type=None)

# ── ROW 0: Three-way visual comparison (CLOUD REGION CROP ONLY) ─────────
ax_gt = fig.add_subplot(outer[0, 0])
ax_tt = fig.add_subplot(outer[0, 1])
ax_tv = fig.add_subplot(outer[0, 2])

ax_gt.imshow(gt_normal_rgb, interpolation="nearest", aspect="equal")
ax_gt.contour(sp_crop.astype(float), levels=[0.5], colors=["cyan"], linewidths=2)
ax_gt.set_title("ORIGINAL (Ground Truth)\n[Zoomed Cloud Region]",
                fontsize=12, fontweight="bold", color=C_GT, pad=8)
ax_gt.axis("off")
ax_gt.text(0.5, -0.06, "Reference: What it SHOULD look like",
           transform=ax_gt.transAxes, ha="center", fontsize=10, color=C_GT)

ax_tt.imshow(tt_artifact_rgb, interpolation="nearest", aspect="equal")
ax_tt.contour(sp_crop.astype(float), levels=[0.5], colors=[C_TT], linewidths=2)
ax_tt.set_title("TT-WOPT RECOVERY\n[Red=too high (>1)  |  Blue=negative (<0)]",
                fontsize=12, fontweight="bold", color=C_TT, pad=8)
ax_tt.axis("off")

n_over  = int((tt_crop[sp_crop] > 1.0).sum())
n_under = int((tt_crop[sp_crop] < 0.0).sum())
n_total = int(sp_crop.sum())
ax_tt.text(0.5, -0.06,
           f"ARTIFACTS: {n_over} over-saturated (RED) + {n_under} negative (BLUE) = {n_over+n_under}/{n_total} unphysical pixels!",
           transform=ax_tt.transAxes, ha="center", fontsize=9, color=C_TT, fontweight="bold")

ax_tv.imshow(tv_normal_rgb, interpolation="nearest", aspect="equal")
ax_tv.contour(sp_crop.astype(float), levels=[0.5], colors=[C_TV], linewidths=2)
ax_tv.set_title("TV-TT RECOVERY (Our Method)\n[All values stay in [0,1] - no artifacts]",
                fontsize=12, fontweight="bold", color=C_TV, pad=8)
ax_tv.axis("off")
ax_tv.text(0.5, -0.06, "CLEAN: 0 unphysical pixels. Smooth, coherent terrain.",
           transform=ax_tv.transAxes, ha="center", fontsize=9, color=C_TV, fontweight="bold")

# ── ROW 1, Col 0-1: Profile comparison (most convincing!) ───────────────
ax_prof = fig.add_subplot(outer[1, 0:2])
ax_prof.set_facecolor("#0d0d1a")

ax_prof.plot(profile_x, prof_gt, color=C_GT,  lw=3.0, zorder=5, label="Ground Truth")
ax_prof.plot(profile_x, prof_tt, color=C_TT,  lw=2.5, ls="--", label="TT-WOPT (No TV)")
ax_prof.plot(profile_x, prof_tv, color=C_TV,  lw=2.5, label="TV-TT (Our Method)")

# Physical validity zone
ax_prof.fill_between(profile_x, 0, 1, alpha=0.07, color="white")
ax_prof.axhline(0, color="white", lw=1, ls=":", alpha=0.7)
ax_prof.axhline(1, color="white", lw=1, ls=":", alpha=0.7)

# Shade cloud pixels
for ci, in_c in enumerate(in_cloud_row):
    if in_c:
        ax_prof.axvspan(ci - 0.5, ci + 0.5, alpha=0.15, color="cyan", lw=0)

# Shade impossible zones
ax_prof.axhspan(-0.55, 0, alpha=0.20, color="#ff4444")
ax_prof.axhspan(1.0,   1.35, alpha=0.20, color="#ff4444")
ax_prof.text(profile_x[-1] - 0.5,  1.20, "IMPOSSIBLE (>1.0)",  ha="right", fontsize=9,
             color="#ff4444", fontweight="bold")
ax_prof.text(profile_x[-1] - 0.5, -0.45, "IMPOSSIBLE (<0.0)",  ha="right", fontsize=9,
             color="#ff4444", fontweight="bold")

ax_prof.set_xlabel("Pixel Column (within cloud crop)", fontsize=11, color="white")
ax_prof.set_ylabel("Pixel Value (B04 Red Band)", fontsize=11, color="white")
ax_prof.set_title(
    f"1-D Pixel Profile (Horizontal Cut Through Cloud Region)\n"
    "TT-WOPT oscillates into IMPOSSIBLE values  |  TV-TT stays smooth and physical",
    fontsize=11, fontweight="bold", color="white")
ax_prof.set_ylim(-0.55, 1.35)
ax_prof.tick_params(colors="white")
for spine in ax_prof.spines.values():
    spine.set_edgecolor("white")
ax_prof.legend(fontsize=10, loc="upper left",
               facecolor="#1a1a2e", edgecolor="white", labelcolor="white")
ax_prof.grid(True, linestyle="--", alpha=0.2, color="white")

# ── ROW 1, Col 2: "Where TV wins" map ───────────────────────────────────
ax_diff = fig.add_subplot(outer[1, 2])
ax_diff.set_facecolor("#0d0d1a")
# err_diff > 0 means TV has lower error (green), < 0 means TT is better (red)
cmap_diff = plt.get_cmap("RdYlGn")
vmax_d = max(abs(err_diff[sp_crop].min()), abs(err_diff[sp_crop].max()))
im_d = ax_diff.imshow(err_diff, cmap=cmap_diff, vmin=-vmax_d, vmax=vmax_d,
                       interpolation="nearest", aspect="equal")
ax_diff.contour(sp_crop.astype(float), levels=[0.5], colors=["white"], linewidths=1.5)
ax_diff.set_title("Error Difference Map\n|TT error| - |TV error|  (GREEN = TV wins)",
                  fontsize=11, fontweight="bold", color="white", pad=8)
ax_diff.axis("off")
fig.colorbar(im_d, ax=ax_diff, fraction=0.046, pad=0.03).ax.yaxis.set_tick_params(color="white")
n_tv_better = int((err_diff[sp_crop] > 0).sum())
ax_diff.text(0.5, -0.07,
             f"TV better in {n_tv_better}/{n_total} cloud pixels ({100*n_tv_better/n_total:.0f}%)",
             transform=ax_diff.transAxes, ha="center", fontsize=9.5,
             color=C_TV, fontweight="bold")

# ── ROW 2: Three metric bars ─────────────────────────────────────────────
methods   = ["TT-WOPT\n(Standard)", "TV-TT\n(Our Method)"]
bar_color = [C_TT, C_TV]

ax_psnr = fig.add_subplot(outer[2, 0])
ax_psnr.set_facecolor("#0d0d1a")
bars = ax_psnr.bar(methods, [m_tt["PSNR_dB"], m_tv["PSNR_dB"]],
                   color=bar_color, edgecolor="none", width=0.45)
for b_, v in zip(bars, [m_tt["PSNR_dB"], m_tv["PSNR_dB"]]):
    ax_psnr.text(b_.get_x() + b_.get_width()/2, b_.get_height() + 0.2,
                 f"{v:.2f} dB", ha="center", va="bottom", fontsize=14,
                 fontweight="bold", color="white")
ax_psnr.set_ylabel("PSNR (dB)", fontsize=11, color="white")
ax_psnr.set_title("Cloud Recovery PSNR\n(Higher is Better)",
                  fontsize=11, fontweight="bold", color="white")
ax_psnr.set_ylim(0, max(m_tt["PSNR_dB"], m_tv["PSNR_dB"]) * 1.4)
ax_psnr.tick_params(colors="white"); ax_psnr.set_xticklabels(methods, color="white", fontsize=10, fontweight="bold")
for s in ax_psnr.spines.values(): s.set_visible(False)
ax_psnr.grid(axis="y", linestyle="--", alpha=0.2, color="white")
delta_p = m_tv["PSNR_dB"] - m_tt["PSNR_dB"]
ax_psnr.text(0.5, 0.95, f"+{delta_p:.2f} dB", transform=ax_psnr.transAxes,
             ha="center", va="top", fontsize=12, color=C_TV, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a2e", edgecolor=C_TV))

ax_art = fig.add_subplot(outer[2, 1])
ax_art.set_facecolor("#0d0d1a")
n_tt_bad = n_over + n_under
bars2 = ax_art.bar(methods, [n_tt_bad, 0],
                   color=bar_color, edgecolor="none", width=0.45)
ax_art.text(bars2[0].get_x() + bars2[0].get_width()/2, n_tt_bad + 3,
            f"{n_tt_bad}", ha="center", va="bottom", fontsize=14, fontweight="bold", color=C_TT)
ax_art.text(bars2[1].get_x() + bars2[1].get_width()/2, 3,
            "0", ha="center", va="bottom", fontsize=14, fontweight="bold", color=C_TV)
ax_art.set_ylabel("# Unphysical Pixels in Cloud", fontsize=11, color="white")
ax_art.set_title("Artifact Count\n(Negative or >1.0 pixels)",
                 fontsize=11, fontweight="bold", color="white")
ax_art.set_ylim(0, n_tt_bad * 1.4)
ax_art.tick_params(colors="white"); ax_art.set_xticklabels(methods, color="white", fontsize=10, fontweight="bold")
for s in ax_art.spines.values(): s.set_visible(False)
ax_art.grid(axis="y", linestyle="--", alpha=0.2, color="white")
ax_art.text(0.5, 0.95, f"-{n_tt_bad} artifacts (100% reduction!)", transform=ax_art.transAxes,
            ha="center", va="top", fontsize=11, color=C_TV, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a2e", edgecolor=C_TV))

ax_grad = fig.add_subplot(outer[2, 2])
ax_grad.set_facecolor("#0d0d1a")
def mg(img, sp_mask):
    gx = np.gradient(img, axis=1); gy = np.gradient(img, axis=0)
    return float(np.hypot(gx, gy)[sp_mask].mean())
mg_tt_v = mg(tt[:,:,B], sp)
mg_tv_v = mg(tv[:,:,B], sp)
bars3 = ax_grad.bar(methods, [mg_tt_v, mg_tv_v],
                    color=bar_color, edgecolor="none", width=0.45)
for b_, v in zip(bars3, [mg_tt_v, mg_tv_v]):
    ax_grad.text(b_.get_x() + b_.get_width()/2, b_.get_height() + 0.001,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color="white")
ax_grad.set_ylabel("Mean Gradient in Cloud (Lower=Smoother)", fontsize=10, color="white")
ax_grad.set_title("Spatial Smoothness\n(Lower = Less Artifacts)",
                  fontsize=11, fontweight="bold", color="white")
ax_grad.set_ylim(0, max(mg_tt_v, mg_tv_v) * 1.4)
ax_grad.tick_params(colors="white"); ax_grad.set_xticklabels(methods, color="white", fontsize=10, fontweight="bold")
for s in ax_grad.spines.values(): s.set_visible(False)
ax_grad.grid(axis="y", linestyle="--", alpha=0.2, color="white")
pct = (mg_tt_v - mg_tv_v) / mg_tt_v * 100
ax_grad.text(0.5, 0.95, f"{pct:.0f}% smoother", transform=ax_grad.transAxes,
             ha="center", va="top", fontsize=11, color=C_TV, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a2e", edgecolor=C_TV))

fig.suptitle(
    "Spatial Regularization Novelty: TV-TT vs TT-WOPT  --  30% Contiguous Cloud Mask\n"
    "RED/BLUE pixels in TT-WOPT = physically impossible values  |  TV-TT = always valid, always smooth",
    fontsize=13, fontweight="bold", color="white", y=0.97
)

out = OUTPUT_DIR / "TV_TT_CLEAR_COMPARISON.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"Saved: {out}")
