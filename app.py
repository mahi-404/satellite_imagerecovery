"""
Interactive Web Application: Satellite Image Recovery via Spatially Regularized Tensor Decomposition
====================================================================================================
User-friendly Streamlit interface for exploring cloud removal and missing-pixel recovery on
Sentinel-2 multispectral imagery and custom RGB images using TV-TR, TV-TT, Adaptive-TT,
TR-ALS, TR-WOPT, TT-WOPT, and Mean-Fill.
"""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tensor_ring import (
    load_patch,
    normalize_patch,
    mean_fill,
    run_tr_als,
    run_tt_wopt,
    evaluate_recovery,
    REG_LAMBDA,
    LEARNING_RATE,
    TR_SWEEPS,
    TR_SIGMA,
)
from future_work import (
    generate_cloud_mask,
    run_tt_wopt_tv,
    run_tr_wopt_tv,
    run_adaptive_tt,
    compute_spatial_gradient_magnitude,
)

# ============================================================
# PAGE CONFIGURATION & STYLING
# ============================================================

st.set_page_config(
    page_title="Satellite Cloud Recovery | Tensor Decomposition",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; color: #ffffff; }
    .hero-banner p { margin: 0; color: #cbd5e1; font-size: 0.98rem; line-height: 1.45; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.8rem 1rem;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SENTINEL_BAND_LABELS = ["B02 (Blue)", "B03 (Green)", "B04 (Red)", "B08 (NIR)"]
RGB_BAND_LABELS = ["Red", "Green", "Blue"]

ALL_METHODS = [
    "TV-TR (Proposed)",
    "TV-TT (Proposed)",
    "TR-ALS (Baseline)",
    "TT-WOPT (Baseline)",
    "TR-WOPT (No TV)",
    "Adaptive-TT",
    "Mean-Fill",
]

DEFAULT_METHODS = [
    "TV-TR (Proposed)",
    "TV-TT (Proposed)",
    "TR-ALS (Baseline)",
    "TT-WOPT (Baseline)",
]

METHOD_COLORS = {
    "TV-TR (Proposed)": "#0f766e",
    "TV-TT (Proposed)": "#d97706",
    "TR-ALS (Baseline)": "#dc2626",
    "TT-WOPT (Baseline)": "#2563eb",
    "TR-WOPT (No TV)": "#7c3aed",
    "Adaptive-TT": "#0284c7",
    "Mean-Fill": "#64748b",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data(show_spinner=False)
def load_sentinel_patch(row: int, col: int, patch_size: int) -> np.ndarray:
    """Load and normalize a Sentinel-2 patch from the bundled 500x500 dataset."""
    raw = load_patch(row, col, patch_size)
    norm, _ = normalize_patch(raw)
    return norm


def load_uploaded_image(uploaded_file, patch_size: int) -> np.ndarray:
    """Load an uploaded PNG/JPG image, center-crop to square, and resize to patch_size."""
    img = Image.open(uploaded_file).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((patch_size, patch_size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def build_mask(
    shape: tuple[int, int, int],
    scenario: str,
    coverage: float,
    seed: int,
) -> np.ndarray:
    """Generate a boolean missing-entry mask (True = missing pixel)."""
    if scenario == "Contiguous Cloud Occlusion":
        sigma = max(6.0, shape[0] * 0.14)
        return generate_cloud_mask(shape, coverage=coverage, blob_sigma=sigma, seed=seed)

    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    total = mask.size
    hidden_idx = rng.choice(total, size=int(coverage * total), replace=False)
    mask.ravel()[hidden_idx] = True
    return mask


def to_rgb_display(tensor: np.ndarray, is_sentinel: bool, mask_2d: np.ndarray | None = None) -> np.ndarray:
    """Convert a (H, W, C) tensor in [0, 1] (possibly with NaNs) into a displayable RGB array."""
    if is_sentinel and tensor.shape[2] >= 3:
        # Sentinel-2 order: [B02=Blue, B03=Green, B04=Red, B08=NIR]
        rgb = np.stack([tensor[:, :, 2], tensor[:, :, 1], tensor[:, :, 0]], axis=-1)
    else:
        rgb = tensor[:, :, :3]

    rgb_clean = np.clip(np.nan_to_num(rgb, nan=1.0), 0.0, 1.0)
    if mask_2d is not None:
        # Tint missing cloud/pixel regions with clean light cloud-white/cyan border cues
        cloud_overlay = np.array([0.93, 0.96, 0.99], dtype=np.float32)
        rgb_clean = np.where(mask_2d[:, :, None], cloud_overlay, rgb_clean)
    return rgb_clean


def build_artifact_highlight(band_2d: np.ndarray) -> np.ndarray:
    """Highlight out-of-range unphysical pixels (<0 in blue, >1 in bright red) over viridis."""
    cmap = plt.get_cmap("viridis")
    clipped = np.clip(band_2d, 0.0, 1.0)
    rgb = cmap(clipped)[:, :, :3].copy()
    rgb[band_2d < 0.0] = [0.15, 0.45, 1.0]
    rgb[band_2d > 1.0] = [1.0, 0.15, 0.2]
    return rgb


def run_single_method(
    method_name: str,
    incomplete: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    rank: int,
    lambda_tv: float,
    iterations: int,
    seed: int,
) -> dict:
    """Execute one tensor completion method and compute evaluation metrics."""
    t0 = time.perf_counter()
    history = []
    extra = {}

    with redirect_stdout(io.StringIO()):
        if method_name == "Mean-Fill":
            raw_pred = mean_fill(incomplete)
        elif method_name == "TR-ALS (Baseline)":
            raw_pred, history = run_tr_als(
                incomplete,
                rank=rank,
                sweeps=TR_SWEEPS,
                reg_lambda=REG_LAMBDA,
                sigma=TR_SIGMA,
                seed=seed,
            )
        elif method_name == "TT-WOPT (Baseline)":
            raw_pred, history = run_tt_wopt(
                incomplete,
                rank=rank,
                iterations=iterations,
                learning_rate=LEARNING_RATE,
                reg_lambda=REG_LAMBDA,
                seed=seed,
            )
        elif method_name == "TR-WOPT (No TV)":
            raw_pred, history = run_tr_wopt_tv(
                incomplete,
                rank=rank,
                iterations=iterations,
                learning_rate=LEARNING_RATE,
                reg_lambda=REG_LAMBDA,
                lambda_tv=0.0,
                seed=seed,
            )
        elif method_name == "TV-TT (Proposed)":
            raw_pred, history = run_tt_wopt_tv(
                incomplete,
                rank=rank,
                iterations=iterations,
                learning_rate=LEARNING_RATE,
                reg_lambda=REG_LAMBDA,
                lambda_tv=lambda_tv,
                seed=seed,
            )
        elif method_name == "TV-TR (Proposed)":
            raw_pred, history = run_tr_wopt_tv(
                incomplete,
                rank=rank,
                iterations=iterations,
                learning_rate=LEARNING_RATE,
                reg_lambda=REG_LAMBDA,
                lambda_tv=lambda_tv,
                seed=seed,
            )
        elif method_name == "Adaptive-TT":
            raw_pred, history, adapt_rank, per_mode_ranks, _ = run_adaptive_tt(
                incomplete,
                energy_threshold=0.94,
                max_rank=10,
                iterations=iterations,
                learning_rate=LEARNING_RATE,
                reg_lambda=REG_LAMBDA,
                seed=seed,
            )
            extra["adaptive_rank"] = adapt_rank
            extra["per_mode_ranks"] = per_mode_ranks
        else:
            raise ValueError(f"Unknown method: {method_name}")

    runtime = time.perf_counter() - t0
    final_pred = np.where(mask, raw_pred, ground_truth)
    metrics = evaluate_recovery(ground_truth, final_pred, mask)

    masked_vals = final_pred[mask]
    unphysical = int(np.sum((masked_vals < 0.0) | (masked_vals > 1.0)))

    ref_band = 2 if ground_truth.shape[2] >= 3 else 0
    grad_map = compute_spatial_gradient_magnitude(final_pred[:, :, ref_band])
    spatial_mask = mask[:, :, 0]
    mean_grad = float(grad_map[spatial_mask].mean()) if spatial_mask.any() else 0.0

    return {
        "method": method_name,
        "prediction": final_pred,
        "history": history,
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
        "PSNR_dB": metrics["PSNR_dB"],
        "Unphysical_Pixels": unphysical,
        "Mean_Gradient": mean_grad,
        "Runtime_s": runtime,
        "extra": extra,
    }


@st.cache_data(show_spinner=False)
def run_benchmark_experiment(
    ground_truth_bytes: bytes,
    shape: tuple[int, int, int],
    scenario: str,
    coverage: float,
    methods: tuple[str, ...],
    rank: int,
    lambda_tv: float,
    iterations: int,
    seed: int,
) -> dict:
    """Run all selected methods on the given tensor and cache results for instant UI switching."""
    ground_truth = np.frombuffer(ground_truth_bytes, dtype=np.float32).reshape(shape).copy()
    mask = build_mask(shape, scenario, coverage, seed)
    incomplete = ground_truth.copy()
    incomplete[mask] = np.nan

    outputs = {}
    for m in methods:
        outputs[m] = run_single_method(
            method_name=m,
            incomplete=incomplete,
            ground_truth=ground_truth,
            mask=mask,
            rank=rank,
            lambda_tv=lambda_tv,
            iterations=iterations,
            seed=seed,
        )

    return {
        "ground_truth": ground_truth,
        "mask": mask,
        "incomplete": incomplete,
        "results": outputs,
    }


def render_comparison_figure(
    exp_data: dict,
    view_mode: str,
    band_idx: int,
    band_label: str,
    is_sentinel: bool,
) -> plt.Figure:
    """Render a side-by-side comparison figure for all selected methods."""
    gt = exp_data["ground_truth"]
    mask = exp_data["mask"]
    incomplete = exp_data["incomplete"]
    results = exp_data["results"]

    panels = [("Ground Truth", gt, None), ("Masked Input", incomplete, None)]
    for name, res in results.items():
        panels.append((name, res["prediction"], res))

    n_panels = len(panels)
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.1 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    for idx, (title, tensor, res) in enumerate(panels):
        ax = axes_flat[idx]

        if view_mode == "True-Color RGB":
            if title == "Masked Input":
                img = to_rgb_display(tensor, is_sentinel, mask_2d=mask[:, :, 0])
            else:
                img = to_rgb_display(tensor, is_sentinel)
            ax.imshow(img, interpolation="nearest")
        elif view_mode == f"Single Band ({band_label})":
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad(color="#e2e8f0")
            band_2d = np.ma.masked_invalid(tensor[:, :, band_idx]) if title == "Masked Input" else np.clip(tensor[:, :, band_idx], 0.0, 1.0)
            ax.imshow(band_2d, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
        elif view_mode == "Absolute Error Map":
            if title == "Ground Truth":
                ax.imshow(to_rgb_display(tensor, is_sentinel), interpolation="nearest")
            elif title == "Masked Input":
                ax.imshow(to_rgb_display(tensor, is_sentinel, mask_2d=mask[:, :, 0]), interpolation="nearest")
            else:
                err = np.abs(tensor[:, :, band_idx] - gt[:, :, band_idx])
                ax.imshow(err, cmap="inferno", vmin=0.0, vmax=0.6, interpolation="nearest")
        else:  # Unphysical Artifact Highlight
            if title == "Masked Input":
                ax.imshow(to_rgb_display(tensor, is_sentinel, mask_2d=mask[:, :, 0]), interpolation="nearest")
            else:
                ax.imshow(build_artifact_highlight(tensor[:, :, band_idx]), interpolation="nearest")

        if res is not None:
            subtitle = f"PSNR: {res['PSNR_dB']:.2f} dB | RMSE: {res['RMSE']:.3f}\nUnphys: {res['Unphysical_Pixels']}"
            ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", color=METHOD_COLORS.get(title, "#0f172a"))
        else:
            ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a")
        ax.axis("off")

    return fig


def render_metrics_chart(results: dict) -> plt.Figure:
    """Create a clean dual bar chart for PSNR and Unphysical Pixel Count."""
    names = list(results.keys())
    short_names = [n.replace(" (Proposed)", "\n(Proposed)").replace(" (Baseline)", "\n(Baseline)") for n in names]
    psnr_vals = [results[n]["PSNR_dB"] for n in names]
    unphys_vals = [results[n]["Unphysical_Pixels"] for n in names]
    colors = [METHOD_COLORS.get(n, "#475569") for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)

    bars1 = ax1.bar(short_names, psnr_vals, color=colors, edgecolor="#1e293b", linewidth=0.8)
    for b, v in zip(bars1, psnr_vals):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_title("Reconstruction Quality (PSNR ↑)", fontweight="bold")
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_ylim(0, max(psnr_vals) * 1.2 + 1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars2 = ax2.bar(short_names, unphys_vals, color=colors, edgecolor="#1e293b", linewidth=0.8)
    ymax2 = max(unphys_vals) if max(unphys_vals) > 0 else 10
    for b, v in zip(bars2, unphys_vals):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + ymax2 * 0.02 + 0.5, f"{v:,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_title("Unphysical Artifacts (<0 or >1) ↓", fontweight="bold")
    ax2.set_ylabel("Pixel Count")
    ax2.set_ylim(0, ymax2 * 1.22 + 5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    return fig


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# ============================================================
# HEADER & SIDEBAR CONTROLS
# ============================================================

st.markdown(
    """
    <div class="hero-banner">
        <h1>🛰️ Satellite Cloud Recovery Lab</h1>
        <p>
            Interactive low-rank tensor completion benchmark comparing <b>TV-TR</b> and <b>TV-TT</b>
            (2D Total Variation spatial regularization) against standard baselines on Copernicus Sentinel-2
            multispectral imagery or any uploaded photo.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("1. Choose Image Source")
    source_mode = st.radio(
        "Input imagery",
        ["Sentinel-2 Multispectral (Bundled)", "Upload Custom Image (PNG / JPG)"],
        help="Use the preloaded 4-band Sentinel-2 dataset or test on your own RGB image.",
    )

    patch_size = 64
    if source_mode == "Sentinel-2 Multispectral (Bundled)":
        region_preset = st.selectbox(
            "Scene Region (from 500×500 Sentinel-2 tile)",
            [
                "Center Region (Default)",
                "Upper-Left Terrain",
                "Lower-Right Agricultural Grid",
                "Custom Coordinates",
            ],
        )
        if region_preset == "Center Region (Default)":
            patch_row, patch_col = 218, 218
        elif region_preset == "Upper-Left Terrain":
            patch_row, patch_col = 64, 64
        elif region_preset == "Lower-Right Agricultural Grid":
            patch_row, patch_col = 360, 360
        else:
            patch_row = st.slider("Top-left Row", 0, 500 - patch_size, 218)
            patch_col = st.slider("Top-left Column", 0, 500 - patch_size, 218)

        ground_truth = load_sentinel_patch(patch_row, patch_col, patch_size)
        is_sentinel = True
        band_labels = SENTINEL_BAND_LABELS
    else:
        uploaded = st.file_uploader("Upload PNG or JPG", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            ground_truth = load_uploaded_image(uploaded, patch_size=64)
            is_sentinel = False
            band_labels = RGB_BAND_LABELS
        else:
            st.info("No file uploaded yet — showing bundled Sentinel-2 scene.")
            ground_truth = load_sentinel_patch(218, 218, patch_size)
            is_sentinel = True
            band_labels = SENTINEL_BAND_LABELS

    st.divider()
    st.header("2. Cloud / Missing Mask")
    scenario = st.radio(
        "Degradation Scenario",
        ["Contiguous Cloud Occlusion", "Random Missing Pixels"],
        help="Contiguous cloud occlusion removes connected spatial blocks where standard low-rank models fail.",
    )
    coverage_pct = st.slider(
        "Missing Coverage (%)",
        min_value=10,
        max_value=50,
        value=30 if scenario == "Contiguous Cloud Occlusion" else 20,
        step=5,
        help="Percentage of pixels hidden by clouds or sensor dropout.",
    )
    coverage = coverage_pct / 100.0

    st.divider()
    st.header("3. Methods to Run")
    selected_methods = st.multiselect(
        "Algorithms",
        ALL_METHODS,
        default=DEFAULT_METHODS,
        help="Pick 2–5 methods to compare side by side.",
    )
    if not selected_methods:
        selected_methods = ["TV-TR (Proposed)", "TR-ALS (Baseline)"]
        st.warning("At least one method is required; using TV-TR and TR-ALS.")

    with st.expander("Advanced Hyperparameters", expanded=False):
        rank = st.slider("Tensor Rank (R)", 2, 8, 4, help="Multilinear rank for TR and TT cores.")
        lambda_tv = st.slider(
            "Spatial TV Weight (λ_TV)",
            min_value=0.0,
            max_value=0.15,
            value=0.05,
            step=0.01,
            help="Higher λ_TV enforces stronger spatial smoothness inside cloud gaps.",
        )
        iterations = st.slider(
            "Adam Iterations (TT / TR-WOPT)",
            min_value=100,
            max_value=400,
            value=250,
            step=50,
            help="Optimization steps for gradient-based methods.",
        )
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

    run_clicked = st.button("🚀 Run Cloud Recovery", type="primary", width="stretch")


# ============================================================
# MAIN TABS
# ============================================================

tab_live, tab_bench, tab_method = st.tabs(
    [
        "🔬 Interactive Recovery Lab",
        "📊 Precomputed Paper Benchmarks",
        "📘 How It Works",
    ]
)

with tab_live:
    # Auto-run on initial load or when user clicks Run; cached by exact config so view switching is instant
    if "active_config" not in st.session_state or run_clicked:
        st.session_state["active_config"] = (
            ground_truth.tobytes(),
            ground_truth.shape,
            scenario,
            coverage,
            tuple(selected_methods),
            rank,
            lambda_tv,
            iterations,
            int(seed),
            is_sentinel,
            band_labels,
        )

    cfg = st.session_state["active_config"]
    pending_changes = cfg[:9] != (
        ground_truth.tobytes(),
        ground_truth.shape,
        scenario,
        coverage,
        tuple(selected_methods),
        rank,
        lambda_tv,
        iterations,
        int(seed),
    )
    if pending_changes:
        st.info("Sidebar settings changed — click **🚀 Run Cloud Recovery** in the sidebar to recompute with the new parameters.")

    with st.spinner("Running tensor completion algorithms..."):
        exp_data = run_benchmark_experiment(*cfg[:9])

    res_dict = exp_data["results"]
    active_is_sentinel = cfg[9]
    active_band_labels = cfg[10]

    # Headline KPIs
    best_method = max(res_dict.values(), key=lambda r: r["PSNR_dB"])
    worst_baseline = min(res_dict.values(), key=lambda r: r["PSNR_dB"])
    psnr_gain = best_method["PSNR_dB"] - worst_baseline["PSNR_dB"]
    max_unphys = max(r["Unphysical_Pixels"] for r in res_dict.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Method", best_method["method"].replace(" (Proposed)", ""), f"{best_method['PSNR_dB']:.2f} dB PSNR")
    c2.metric("PSNR Gain vs Lowest Baseline", f"+{psnr_gain:.2f} dB", f"RMSE {best_method['RMSE']:.4f}")
    c3.metric("Unphysical Pixels (Best)", f"{best_method['Unphysical_Pixels']:,}", f"Down from {max_unphys:,}")
    c4.metric("Best Method Runtime", f"{best_method['Runtime_s']:.2f} s", f"{int(cfg[3]*100)}% {cfg[2].split()[0]} mask")

    # Display controls
    st.subheader("Visual Comparison")
    vc1, vc2 = st.columns([2, 1])
    with vc1:
        view_options = [
            "True-Color RGB",
            "Absolute Error Map",
            "Unphysical Artifact Highlight",
        ] + [f"Single Band ({lbl})" for lbl in active_band_labels]
        view_mode = st.selectbox(
            "Display Mode",
            view_options,
            help="Switch views instantly without re-running optimization. Red/blue neon in Artifact Highlight marks out-of-range (<0 or >1) failures.",
        )
    with vc2:
        default_band = 2 if active_is_sentinel else 0
        if view_mode.startswith("Single Band ("):
            selected_band_label = view_mode[len("Single Band ("):-1]
            band_idx = active_band_labels.index(selected_band_label)
        else:
            selected_band_label = st.selectbox("Reference Band for Error / Artifacts", active_band_labels, index=default_band)
            band_idx = active_band_labels.index(selected_band_label)

    comp_fig = render_comparison_figure(exp_data, view_mode, band_idx, selected_band_label, active_is_sentinel)
    st.pyplot(comp_fig, width="stretch")
    comp_png = fig_to_png_bytes(comp_fig)
    plt.close(comp_fig)

    # Quantitative Table + Charts
    st.subheader("Quantitative Metrics & Convergence")
    table_rows = []
    for name, r in res_dict.items():
        table_rows.append(
            {
                "Method": name,
                "PSNR (dB) ↑": round(r["PSNR_dB"], 2),
                "RMSE ↓": round(r["RMSE"], 5),
                "MAE ↓": round(r["MAE"], 5),
                "Unphysical Pixels ↓": r["Unphysical_Pixels"],
                "Mean Spatial Gradient ↓": round(r["Mean_Gradient"], 4),
                "Runtime (s)": round(r["Runtime_s"], 2),
            }
        )
    metrics_df = pd.DataFrame(table_rows).sort_values(by="PSNR (dB) ↑", ascending=False).reset_index(drop=True)
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    ch1, ch2 = st.columns([1.3, 1.0])
    with ch1:
        bar_fig = render_metrics_chart(res_dict)
        st.pyplot(bar_fig, width="stretch")
        plt.close(bar_fig)
    with ch2:
        conv_fig, ax_conv = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)
        plotted = False
        for name, r in res_dict.items():
            if len(r["history"]) > 1:
                ax_conv.plot(r["history"], label=name, color=METHOD_COLORS.get(name, "#334155"), linewidth=2.0)
                plotted = True
        ax_conv.set_title("Observed-Region Training Convergence", fontweight="bold")
        ax_conv.set_xlabel("Iteration / Sweep")
        ax_conv.set_ylabel("Observed RMSE")
        ax_conv.grid(True, linestyle="--", alpha=0.4)
        ax_conv.spines["top"].set_visible(False)
        ax_conv.spines["right"].set_visible(False)
        if plotted:
            ax_conv.legend(fontsize=8.5, frameon=False)
        st.pyplot(conv_fig, width="stretch")
        plt.close(conv_fig)

    # Downloads
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Comparison Figure (PNG)",
            data=comp_png,
            file_name="satellite_cloud_recovery_comparison.png",
            mime="image/png",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Metrics Table (CSV)",
            data=metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="cloud_recovery_metrics.csv",
            mime="text/csv",
            width="stretch",
        )


with tab_bench:
    st.subheader("Precomputed Research Results (`results/`)")
    st.caption("Exact benchmark CSVs and publication figures generated by the repository scripts.")

    csv_files = {
        "30% Contiguous Cloud Occlusion (Sentinel-2)": PROJECT_ROOT / "results" / "tv_tr_cloud_metrics.csv",
        "Extended 5-Method Comparison (20% Random Mask)": PROJECT_ROOT / "results" / "full_metrics.csv",
        "Phase 1 Baselines (20% Random Mask)": PROJECT_ROOT / "results" / "metrics.csv",
        "Tree RGB Generalization — 30% Contiguous Occlusion": PROJECT_ROOT / "results" / "tree_occlusion_metrics.csv",
        "Tree RGB Generalization — 20% Random Missing": PROJECT_ROOT / "results" / "tree_random_missing_metrics.csv",
    }
    selected_csv_label = st.selectbox("Select Benchmark Table", list(csv_files.keys()))
    csv_path = csv_files[selected_csv_label]
    if csv_path.exists():
        st.dataframe(pd.read_csv(csv_path), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Publication Figures Gallery")
    fig_groups = {
        "Cloud Occlusion & Spatial TV Regularization": [
            ("TV-TR vs Baselines (Cloud Mask)", "tv_tr_cloud_comparison.png"),
            ("Spatial TV Generalization (TT & TR)", "spatial_regularization_generalization.png"),
            ("TV-TT Final Showcase", "cloud_spatial_regularization_FINAL.png"),
            ("TV Gradient Visualization", "tv_gradient_visualization.png"),
        ],
        "Baseline & Adaptive Rank Analysis": [
            ("RGB Overview Comparison", "rgb_overview_comparison.png"),
            ("Full Accuracy Comparison", "full_accuracy_comparison.png"),
            ("Adaptive-TT Singular Value Spectra", "adaptive_rank_spectra.png"),
            ("Multi-Metric Radar Chart", "radar_comparison.png"),
        ],
    }
    group_choice = st.radio("Figure Group", list(fig_groups.keys()), horizontal=True)
    cols = st.columns(2)
    for i, (caption, fname) in enumerate(fig_groups[group_choice]):
        fpath = PROJECT_ROOT / "results" / "figures" / fname
        if fpath.exists():
            with cols[i % 2]:
                st.image(str(fpath), caption=caption, width="stretch")


with tab_method:
    st.subheader("Why 2D Total Variation Matters for Cloud Removal")
    st.markdown(
        """
        ### 1. The Contiguous Cloud Failure Mode
        Standard tensor completion (**TR-ALS**, **TT-WOPT**, **TR-WOPT**) optimizes data fidelity **only over observed pixels** ($W \\odot \\hat{\\mathcal{X}} \\approx W \\odot \\mathcal{X}$).
        - When missing pixels are **randomly scattered** (20% random dropout), every pixel has nearby observed neighbors, so global low-rank structure interpolates accurately (`TR-ALS` reaches `25.78 dB`).
        - When **entire contiguous regions are hidden by clouds**, $W_{i,j} = 0$ across a wide spatial block. Inside that cloud gap, the data-fidelity gradient is **strictly zero**, allowing tensor cores to oscillate wildly and produce severe spikes and out-of-range reflectances (`< 0` or `> 1`).

        ### 2. Our Solution: TV-TT & TV-TR
        We augment the weighted tensor optimization objective with an explicit **2D Spatial Total Variation (TV)** penalty over the *entire* reconstructed image $\\hat{\\mathcal{X}}$:
        $$
        \\min_{\\{\\mathcal{G}^{(n)}\\}} \\frac{1}{2|\\Omega|} \\| W \\odot (\\mathcal{X} - \\hat{\\mathcal{X}}) \\|_F^2 + \\lambda_{\\text{reg}} \\sum_n \\|\\mathcal{G}^{(n)}\\|_F^2 + \\lambda_{\\text{TV}} \\cdot \\text{TV}_{2D}(\\hat{\\mathcal{X}})
        $$
        Because $\\text{TV}_{2D}(\\hat{\\mathcal{X}})$ couples adjacent spatial pixels **inside and across the cloud boundary**, PyTorch autograd propagates smooth spatial gradients directly into the occluded cloud core—eliminating unphysical artifacts while preserving terrain edges.

        ### 3. Project Artifacts
        - **Source code**: `src/tensor_ring.py`, `src/future_work.py`, `src/tv_tr_experiment.py`
        - **Full Report**: `report/Report.docx`
        - **Presentation**: `slides/Phase3_Final_Tensor_Presentation.pptx`
        """
    )
