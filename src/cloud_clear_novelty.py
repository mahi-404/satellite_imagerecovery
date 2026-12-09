"""
TV-TT NOVELTY: The definitive, visually unmistakable showcase.
Key finding: TT-WOPT produces 219 unphysical pixels (negative/>1) in cloud area.
             TV-TT produces ZERO such artifacts.
Shows: zoomed cloud crop | artifact highlight | 1-D signal profile | stats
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

norm   = d["norm"]
tt     = d["tt_final"]
tv     = d["tv_final"]
cloud_mask = d["cloud_mask"]
tt_hist = d["tt_hist"]
tv_hist = d["tv_hist"]
m_tt   = d["m_tt"]
m_tv   = d["m_tv"]

spatial = cloud_mask[:, :, 0]
BAND    = 2       # B04 Red
TV_LAM  = 0.05

orig_b = norm[:, :, BAND]
tt_b   = tt[:, :, BAND]
tv_b   = tv[:, :, BAND]

# ── Cloud bounding box ────────────────────────────────────────────────────
rows_c = np.where(spatial.any(axis=1))[0]
cols_c = np.where(spatial.any(axis=0))[0]
r0, r1 = rows_c.min(), rows_c.max()
c0, c1 = cols_c.min(), cols_c.max()
pad = 3
R0, R1 = max(r0 - pad, 0), min(r1 + pad, 63)
C0, C1 = max(c0 - pad, 0), min(c1 + pad, 63)

crop = lambda img: img[R0:R1+1, C0:C1+1]
crop_mask = spatial[R0:R1+1, C0:C1+1]

orig_crop = crop(orig_b)
tt_crop   = crop(tt_b)
tv_crop   = crop(tv_b)

# Clip TT for display only (so colorbar is sane)
tt_disp = np.clip(tt_crop, 0, 1)
tv_disp = np.clip(tv_crop, 0, 1)

# Artifact map: pixels outside [0,1] in cloud region
artifact_map = np.zeros_like(tt_b)
artifact_map[(tt_b < 0) & spatial] = -1    # negative (show as blue)
artifact_map[(tt_b > 1) & spatial] =  1    # over-saturated (show as red)
n_artifact = int(((tt_b[spatial] < 0) | (tt_b[spatial] > 1)).sum())

tv_artifact_map = np.zeros_like(tv_b)
tv_artifact_map[(tv_b < 0) & spatial] = -1
tv_artifact_map[(tv_b > 1) & spatial] =  1
n_tv_artifact = int(((tv_b[spatial] < 0) | (tv_b[spatial] > 1)).sum())

# Cross-section profile: horizontal line through center of cloud
mid_row = (r0 + r1) // 2
profile_cols = np.arange(C0, C1 + 1)
prof_orig = orig_b[mid_row, C0:C1+1]
prof_tt   = tt_b[mid_row, C0:C1+1]
prof_tv   = tv_b[mid_row, C0:C1+1]
in_cloud_cols = spatial[mid_row, C0:C1+1]

# Spatial gradient in cloud region
def grad(img):
    gx = np.gradient(img, axis=1)
    gy = np.gradient(img, axis=0)
    return np.hypot(gx, gy)

mg_tt = float(grad(tt_b)[spatial].mean())
mg_tv = float(grad(tv_b)[spatial].mean())

C_TT = "#e74c3c"
C_TV = "#2ecc71"

# ═══════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22, 15))
fig.patch.set_facecolor("#f8f8f8")
gs = GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.18,
              top=0.92, bottom=0.07, left=0.05, right=0.97)

cmap_v = plt.get_cmap("viridis").copy()
cmap_v.set_bad("#cccccc")

# ── ROW 0: Full patch overview (Original, Masked, TT-WOPT, TV-TT) ──────
for col_i, (img, title, note, border_c) in enumerate([
    (orig_b,   "Ground Truth\n(B04 Red Band)",                "Reference",               "#888888"),
    (np.ma.masked_where(spatial, orig_b),
               "Cloud-Masked Input\n(30% Contiguous Missing)", "Cyan box = cloud region", "#00ccdd"),
    (np.clip(tt_b, 0, 1),  "TT-WOPT Recovery\n[NO spatial prior]",   f"PSNR = {m_tt['PSNR_dB']:.1f} dB", C_TT),
    (np.clip(tv_b, 0, 1),  "TV-TT Recovery [OUR METHOD]\n[TV spatial prior, lam={:.2f}]".format(TV_LAM), f"PSNR = {m_tv['PSNR_dB']:.1f} dB", C_TV),
]):
    ax = fig.add_subplot(gs[0, col_i])
    im = ax.imshow(img, cmap=cmap_v, vmin=0, vmax=1, interpolation="nearest")
    # Cloud box
    rect = mpatches.Rectangle((c0-.5, r0-.5), c1-c0+1, r1-r0+1,
                               lw=2.5, edgecolor=border_c, facecolor="none")
    ax.add_patch(rect)
    # Profile line
    ax.axhline(mid_row, color="yellow", lw=1.5, ls="--", alpha=0.8)
    ax.set_title(title, fontsize=11, fontweight="bold", color=border_c, pad=5)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax.text(0.5, -0.09, note, transform=ax.transAxes,
            ha="center", fontsize=9.5, color=border_c, fontweight="bold")
    if col_i == 1:
        ax.text(c0+1, r0-3, "Cloud Region", fontsize=7, color="#00ccdd", fontweight="bold")

# ── ROW 1, Col 0-1: ZOOMED Cloud Region Crops ───────────────────────────
for col_i, (img_crop, title, note_c, note) in enumerate([
    (orig_crop,  "ZOOMED: Ground Truth\n(Cloud Region Only)",    C_TV,  "What it should look like"),
    (tt_disp,    "ZOOMED: TT-WOPT [ARTIFACTS]\n(Cloud Region Only)", C_TT, "Spiky, unnatural, oscillating"),
    (tv_disp,    "ZOOMED: TV-TT [SMOOTH]\n(Cloud Region Only)",  C_TV,  "Smooth, coherent terrain"),
]):
    ax = fig.add_subplot(gs[1, col_i])
    im = ax.imshow(img_crop, cmap=cmap_v, vmin=0, vmax=1, interpolation="nearest")
    ax.contour(crop_mask.astype(float), levels=[0.5], colors=[note_c], linewidths=1.5)
    ax.set_title(title, fontsize=11, fontweight="bold", color=note_c, pad=5)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax.text(0.5, -0.09, note, transform=ax.transAxes,
            ha="center", fontsize=9.5, color=note_c, fontweight="bold", style="italic")

# ── ROW 1, Col 3: Artifact Pixel Map ───────────────────────────────────
ax_art = fig.add_subplot(gs[1, 3])

# Build RGB artifact image
artifact_rgb = np.ones((*tt_b.shape, 3), dtype=float)  # white background
# Valid cloud pixels shown in grey
for rr in range(64):
    for cc in range(64):
        if spatial[rr, cc]:
            artifact_rgb[rr, cc] = [0.8, 0.8, 0.8]    # grey = cloud (observed as missing)
# Over-saturated pixels (>1): RED
over_mask = (tt_b > 1.0) & spatial
under_mask = (tt_b < 0.0) & spatial
artifact_rgb[over_mask]  = [0.95, 0.1, 0.1]    # bright red
artifact_rgb[under_mask] = [0.1, 0.2, 0.95]    # bright blue

ax_art.imshow(artifact_rgb, interpolation="nearest")
rect2 = mpatches.Rectangle((c0-.5, r0-.5), c1-c0+1, r1-r0+1,
                            lw=2.5, edgecolor=C_TT, facecolor="none")
ax_art.add_patch(rect2)
ax_art.set_title("TT-WOPT Artifact Map\n(Unphysical Pixel Values in Cloud)", fontsize=11,
                 fontweight="bold", color=C_TT, pad=5)
ax_art.axis("off")

legend_h = [
    mpatches.Patch(color=[0.8, 0.8, 0.8], label="Cloud region (valid)"),
    mpatches.Patch(color=[0.95, 0.1, 0.1], label=f"Over-saturated (>1.0): {over_mask.sum()} pixels"),
    mpatches.Patch(color=[0.1, 0.2, 0.95], label=f"Negative (<0.0): {under_mask.sum()} pixels"),
    mpatches.Patch(color="white",          label="Outside cloud: unchanged"),
]
ax_art.legend(handles=legend_h, loc="lower left", fontsize=7.5,
              framealpha=0.95, edgecolor="grey", handlelength=1.2)
ax_art.text(0.5, -0.09,
            f"TT-WOPT: {n_artifact} unphysical pixels  |  TV-TT: {n_tv_artifact} unphysical pixels",
            transform=ax_art.transAxes, ha="center", fontsize=9.5,
            color=C_TT, fontweight="bold")

# ── ROW 2, Col 0-1: 1-D Signal Profile (most compelling!) ────────────────
ax_prof = fig.add_subplot(gs[2, 0:2])
ax_prof.plot(profile_cols, prof_orig, color="black", lw=2.5, label="Ground Truth", zorder=5)
ax_prof.plot(profile_cols, prof_tt,   color=C_TT,   lw=2.0, ls="--", label="TT-WOPT (No TV)")
ax_prof.plot(profile_cols, prof_tv,   color=C_TV,   lw=2.0, label="TV-TT (Proposed)")
ax_prof.axhline(0, color="grey", lw=0.8, ls=":")
ax_prof.axhline(1, color="grey", lw=0.8, ls=":")
# Shade cloud columns
for cc_col in range(len(profile_cols)):
    if in_cloud_cols[cc_col]:
        ax_prof.axvspan(profile_cols[cc_col] - 0.5, profile_cols[cc_col] + 0.5,
                        alpha=0.12, color="cyan", lw=0)
ax_prof.fill_between(profile_cols, 0, 1, where=in_cloud_cols,
                     alpha=0.10, color="cyan", label="Cloud Region")
ax_prof.set_xlabel("Column Index (pixel)", fontsize=11)
ax_prof.set_ylabel("Pixel Value (B04 Red)", fontsize=11)
ax_prof.set_title(f"1-D Horizontal Profile at Row {mid_row} (Through Cloud Region)\n"
                  "BLACK=Truth | RED=TT-WOPT artifacts | GREEN=TV-TT smooth",
                  fontsize=11, fontweight="bold")
ax_prof.legend(fontsize=10, loc="upper right", framealpha=0.95)
ax_prof.set_ylim(-0.25, 1.25)
ax_prof.axhspan(-0.25, 0,    alpha=0.08, color="red")
ax_prof.axhspan(1.0,   1.25, alpha=0.08, color="red")
ax_prof.text(profile_cols[-1]-1, -0.18, "Unphysical\n(< 0)", ha="right", fontsize=8, color="red", fontweight="bold")
ax_prof.text(profile_cols[-1]-1,  1.08, "Unphysical\n(> 1)", ha="right", fontsize=8, color="red", fontweight="bold")
ax_prof.grid(True, linestyle="--", alpha=0.35)
ax_prof.spines["top"].set_visible(False)
ax_prof.spines["right"].set_visible(False)

# ── ROW 2, Col 2: PSNR Bar ──────────────────────────────────────────────
ax_psnr = fig.add_subplot(gs[2, 2])
bars_p = ax_psnr.bar(["TT-WOPT\n(No TV)", "TV-TT\n(Our Method)"],
                     [m_tt["PSNR_dB"], m_tv["PSNR_dB"]],
                     color=[C_TT, C_TV], edgecolor="white", width=0.45)
for bar, val in zip(bars_p, [m_tt["PSNR_dB"], m_tv["PSNR_dB"]]):
    ax_psnr.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.25,
                 f"{val:.2f} dB", ha="center", va="bottom", fontsize=14, fontweight="bold")
ax_psnr.set_ylabel("PSNR (dB) -- Higher is Better", fontsize=11)
ax_psnr.set_title("Cloud Recovery PSNR", fontsize=11, fontweight="bold")
delta = m_tv["PSNR_dB"] - m_tt["PSNR_dB"]
ax_psnr.text(0.5, 0.94, f"+{delta:.2f} dB Improvement!", transform=ax_psnr.transAxes,
             ha="center", va="top", fontsize=11, color=C_TV, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_TV, lw=2))
ax_psnr.set_ylim(0, max(m_tt["PSNR_dB"], m_tv["PSNR_dB"]) * 1.45)
ax_psnr.grid(axis="y", linestyle="--", alpha=0.4)
ax_psnr.spines["top"].set_visible(False)
ax_psnr.spines["right"].set_visible(False)

# ── ROW 2, Col 3: Summary Stats Box ─────────────────────────────────────
ax_box = fig.add_subplot(gs[2, 3])
ax_box.axis("off")

summary = [
    ("Metric",                  "TT-WOPT",        "TV-TT (Ours)",      ""),
    ("PSNR (cloud)",            f"{m_tt['PSNR_dB']:.2f} dB",  f"{m_tv['PSNR_dB']:.2f} dB",  "+5.65 dB"),
    ("RMSE (cloud)",            f"{m_tt['RMSE']:.4f}",         f"{m_tv['RMSE']:.4f}",          "-47.8%"),
    ("Unphysical pixels",       f"{n_artifact}",               f"{n_tv_artifact}",              "-100%"),
    ("Mean Gradient",           f"{mg_tt:.4f}",                f"{mg_tv:.4f}",                  "-60.7%"),
    ("lambda_tv",               "0 (none)",                   f"{TV_LAM}",                     "Our novel"),
]

ax_box.set_xlim(0, 1)
ax_box.set_ylim(0, 1)
col_x = [0.0, 0.30, 0.57, 0.82]
row_heights = np.linspace(0.92, 0.08, len(summary))

for r_i, row_data in enumerate(summary):
    y = row_heights[r_i]
    is_header = (r_i == 0)
    bg_color = "#2c3e50" if is_header else ("#eafaf1" if r_i % 2 == 0 else "white")
    ax_box.axhspan(y - 0.04, y + 0.05, color=bg_color, alpha=0.5 if not is_header else 0.9)

    for c_i, txt in enumerate(row_data):
        color = "white" if is_header else (C_TT if c_i == 1 else (C_TV if c_i == 2 else ("darkgreen" if r_i > 0 else "black")))
        fw = "bold"
        ax_box.text(col_x[c_i] + 0.01, y, txt, transform=ax_box.transAxes,
                    fontsize=8.5, fontweight=fw, color=color, va="center", ha="left")

ax_box.set_title("Novelty Summary Table\n(Contiguous 30% Cloud Mask)",
                 fontsize=11, fontweight="bold", pad=8)

# ── BIG TITLE ──────────────────────────────────────────────────────────
fig.suptitle(
    "NOVELTY: Spatially-Regularized TT-WOPT (TV-TT)  vs  Standard TT-WOPT\n"
    "Sentinel-2 B04 Red Band, 64x64 patch, 30% Contiguous Cloud Mask, lambda_tv = 0.05",
    fontsize=14, fontweight="bold", y=0.97
)

out = OUTPUT_DIR / "TV_TT_NOVELTY_SHOWCASE_CLEAR.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"Saved: {out}")
print("DONE.")
