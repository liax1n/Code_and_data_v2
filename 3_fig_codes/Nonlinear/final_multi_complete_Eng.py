# -*- coding: utf-8 -*-
"""
Three-factor additivity analysis for WTD, ET, and streamflow (Section 4.4.1).

Reference: S2 (A=0, B=0, C=0).
A = S1 - S2; B = S5 - S2; C = S6 - S2.
Combined = S8 - S2; linear = A + B + C.
Nonlinear residual = combined - linear.

WTD and ET use the MUUS boundary when available.
Streamflow uses all input CSV records.
"""

from __future__ import annotations

import os
import sys
import json
import traceback
from dataclasses import dataclass, asdict

# GDAL / PROJ setup
CONDA_PREFIX = sys.prefix
GDAL_DATA_CANDIDATES = [
    os.path.join(CONDA_PREFIX, "Library", "share", "gdal"),
    os.path.join(CONDA_PREFIX, "share", "gdal"),
]
PROJ_DATA_CANDIDATES = [
    os.path.join(CONDA_PREFIX, "Library", "share", "proj"),
    os.path.join(CONDA_PREFIX, "share", "proj"),
]
GDAL_BIN_CANDIDATES = [
    os.path.join(CONDA_PREFIX, "Library", "bin"),
    os.path.join(CONDA_PREFIX, "bin"),
]

for p in GDAL_DATA_CANDIDATES:
    if os.path.exists(p):
        os.environ["GDAL_DATA"] = p
        break

for p in PROJ_DATA_CANDIDATES:
    if os.path.exists(p):
        os.environ["PROJ_LIB"] = p
        os.environ["PROJ_DATA"] = p
        break

for p in GDAL_BIN_CANDIDATES:
    if os.path.exists(p):
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
        break

print("GDAL_DATA =", os.environ.get("GDAL_DATA"))
print("PROJ_LIB  =", os.environ.get("PROJ_LIB"))
print("PROJ_DATA =", os.environ.get("PROJ_DATA"))

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from rasterio.features import rasterize
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import geopandas as gpd
from scipy.stats import wilcoxon, gaussian_kde

try:
    from libpysal.weights import KNN
    from esda.moran import Moran, Moran_Local
    HAS_PYSAL = True
except Exception:
    HAS_PYSAL = False

# Plot style
plt.rcParams["font.family"] = "Arial"
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.titlesize": 17,
})

# File paths and settings
NPY_DIR = r"./1_WTD_npy"
ET_DIR = r"../4.3 ET-WTD/1_ET_npy_new"
Q_DIR = r"./1_Q_csv"
OUTPUT_DIR = r"./Figure_4_4_2_full_three_factor3"

LON_MIN, LON_MAX = 107.3, 110.6
LAT_MIN, LAT_MAX = 37.4, 39.4
CRS_WGS84 = "EPSG:4326"

VMIN_DELTA = -0.50
VMAX_DELTA = 0.50
VMIN_NONLIN = -0.10
VMAX_NONLIN = 0.10

MORAN_PERMUTATIONS = 499
LOCAL_KNN_K = 8
LOCAL_SIGNIFICANCE_LEVEL = 0.05
SIGNIFICANT_POINT_STEP = 6
D_PLOT_MAX_POINTS = 12000

SAVE_TIF = True

SCENARIO_FILES = {
    1: os.path.join(NPY_DIR, "WTD_daily_all1.npy"),
    2: os.path.join(NPY_DIR, "WTD_daily_all2.npy"),
    5: os.path.join(NPY_DIR, "WTD_daily_all5.npy"),
    6: os.path.join(NPY_DIR, "WTD_daily_all6.npy"),
    8: os.path.join(NPY_DIR, "WTD_daily_all8.npy"),
}

ET_FILES = {
    1: os.path.join(ET_DIR, "ET_daily_all1.npy"),
    2: os.path.join(ET_DIR, "ET_daily_all2.npy"),
    5: os.path.join(ET_DIR, "ET_daily_all5.npy"),
    6: os.path.join(ET_DIR, "ET_daily_all6.npy"),
    8: os.path.join(ET_DIR, "ET_daily_all8.npy"),
}

POSSIBLE_SHP_PATHS = [
    os.path.join("boundary", "MUUS.shp"),
    os.path.join(NPY_DIR, "boundary_WGS.shp"),
    os.path.join(NPY_DIR, "boundary.shp"),
    "./boundary_WGS.shp",
    "./boundary.shp",
]

# Load boundary
def _find_boundary_path():
    for path in POSSIBLE_SHP_PATHS:
        if os.path.exists(path):
            return path

    if os.path.exists(NPY_DIR):
        for root, _, files in os.walk(NPY_DIR):
            for file in files:
                if file.lower().endswith(".shp"):
                    return os.path.join(root, file)
    return None


def load_boundary_safe(shp_file_path):
    if shp_file_path is None:
        print("Warning: Shapefile not found.")
        return None

    print(f"\nLoading boundary: {shp_file_path}")

    try:
        gdf = gpd.read_file(shp_file_path, engine="fiona")
        print("Boundary loaded with GeoPandas (Fiona).")
        print("CRS:", gdf.crs)
        try:
            if gdf.crs is None:
                gdf = gdf.set_crs(CRS_WGS84, allow_override=True)
            elif str(gdf.crs) != CRS_WGS84:
                gdf = gdf.to_crs(CRS_WGS84)
        except Exception as exc:
            print(f"Warning: CRS processing failed; continuing: {exc}")
        return gdf
    except Exception as e:
        print("Warning: GeoPandas (Fiona) failed.")
        print("Error:", e)

    try:
        gdf = gpd.read_file(shp_file_path)
        print("Boundary loaded with GeoPandas.")
        print("CRS:", gdf.crs)
        try:
            if gdf.crs is None:
                gdf = gdf.set_crs(CRS_WGS84, allow_override=True)
            elif str(gdf.crs) != CRS_WGS84:
                gdf = gdf.to_crs(CRS_WGS84)
        except Exception as exc:
            print(f"Warning: CRS processing failed; continuing: {exc}")
        return gdf
    except Exception as e:
        print("Warning: GeoPandas failed; check GDAL/PROJ.")
        print("Error:", e)

    try:
        print("Trying PyShp without CRS parsing.")
        import shapefile
        from shapely.geometry import shape

        sf = shapefile.Reader(shp_file_path)
        geoms = [shape(s.__geo_interface__) for s in sf.shapes()]
        gdf = gpd.GeoDataFrame(geometry=geoms)
        print("Boundary loaded with PyShp (no CRS).")
        return gdf
    except Exception as e:
        print("PyShp failed.")
        print("Error:", e)
        return None


def load_boundary():
    shp_path = _find_boundary_path()
    if shp_path is None:
        print("Warning: No boundary found; using the full grid.")
        return None
    return load_boundary_safe(shp_path)

# Summary statistics container
@dataclass
class SummaryStats:
    mean_nonlin: float
    std_nonlin: float
    median_nonlin: float
    q25_nonlin: float
    q75_nonlin: float
    min_nonlin: float
    max_nonlin: float
    positive_area_ratio_percent: float
    negative_area_ratio_percent: float
    wilcoxon_p_value: float
    slope_combined_vs_linear: float
    intercept_combined_vs_linear: float
    r2_combined_vs_linear: float
    rmse_combined_vs_linear: float
    max_combined: float
    max_linear: float
    moran_i: float
    moran_p_value: float
    local_significant_ratio_percent: float
    mean_combined: float
    mean_linear: float
    median_combined: float
    median_linear: float
    q25_combined: float
    q25_linear: float
    q75_combined: float
    q75_linear: float
    min_combined: float
    min_linear: float
    n_valid_pixels: int

# Utility functions
def degree_formatter_x(x, pos):
    return f"{int(x)}°E"

def degree_formatter_y(y, pos):
    return f"{int(y)}°N"

def load_mean_array(npy_file):
    if not os.path.exists(npy_file):
        raise FileNotFoundError(f"File not found: {npy_file}")
    arr = np.load(npy_file)
    if arr.ndim == 3:
        arr = np.nanmean(arr, axis=0)
    elif arr.ndim != 2:
        raise ValueError(f"Only 2D or 3D arrays are supported, got ndim={arr.ndim}")
    return arr.astype(np.float64)

def save_tif(array, out_file):
    ny, nx = array.shape
    transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, nx, ny)
    with rasterio.open(
        out_file, "w", driver="GTiff",
        height=ny, width=nx, count=1,
        dtype="float32", crs=CRS_WGS84,
        transform=transform, nodata=np.nan,
    ) as dst:
        dst.write(array.astype(np.float32), 1)

def draw_map(ax, array, title, cmap, vmin, vmax, gdf=None):
    im = ax.imshow(
        array, cmap=cmap, origin="upper",
        vmin=vmin, vmax=vmax,
        extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
    )
    if gdf is not None and len(gdf) > 0:
        try:
            gdf.plot(ax=ax, edgecolor="black", linewidth=1.0, facecolor="none")
        except Exception as exc:
            print(f"Warning: Boundary plotting failed: {exc}")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xticks([108, 109, 110])
    ax.set_yticks([38, 39])
    ax.xaxis.set_major_formatter(FuncFormatter(degree_formatter_x))
    ax.yaxis.set_major_formatter(FuncFormatter(degree_formatter_y))
    ax.set_title(title, pad=8)
    return im

def pixel_centers_from_mask(mask):
    rows, cols = np.where(mask)
    ny, nx = mask.shape
    dx = (LON_MAX - LON_MIN) / nx
    dy = (LAT_MAX - LAT_MIN) / ny
    xs = LON_MIN + (cols + 0.5) * dx
    ys = LAT_MAX - (rows + 0.5) * dy
    return rows, cols, xs, ys

def sample_xy(x, y, n=D_PLOT_MAX_POINTS, seed=42):
    if len(x) <= n:
        return x, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx], y[idx]

def _safe_array(arr):
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]

def build_inside_mask(shape, gdf):
    """Rasterize the boundary to the model grid."""
    ny, nx = shape
    if gdf is None:
        return np.ones(shape, dtype=bool)

    transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, nx, ny)
    gdf_wgs = gdf.copy()
    if gdf_wgs.crs is not None and str(gdf_wgs.crs) != CRS_WGS84:
        gdf_wgs = gdf_wgs.to_crs(CRS_WGS84)

    inside = rasterize(
        [(geom, 1) for geom in gdf_wgs.geometry],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    ).astype(bool)
    return inside

def compute_effects(s1, s2, s5, s6, s8):
    """
    Scenario coding:
        S2 = (A0, B0, C0), common reference
        S1 = (A1, B0, C0)
        S5 = (A0, B1, C0)
        S6 = (A0, B0, C1)
        S8 = (A1, B1, C1)
    """
    e_a = s1 - s2
    e_b = s5 - s2
    e_c = s6 - s2
    delta_combined = s8 - s2
    delta_linear = e_a + e_b + e_c
    delta_nonlin = delta_combined - delta_linear
    return e_a, e_b, e_c, delta_combined, delta_linear, delta_nonlin

def build_significance_mask(delta_nonlin, mask,
                            permutations=MORAN_PERMUTATIONS,
                            k=LOCAL_KNN_K,
                            alpha=LOCAL_SIGNIFICANCE_LEVEL):
    sig_mask = np.zeros(mask.shape, dtype=bool)
    rows, cols, xs, ys = pixel_centers_from_mask(mask)
    values = delta_nonlin[rows, cols]
    valid = ~np.isnan(values)
    rows, cols, xs, ys, values = rows[valid], cols[valid], xs[valid], ys[valid], values[valid]

    if len(values) < max(20, k + 2):
        return np.nan, np.nan, sig_mask, "insufficient_data"

    if HAS_PYSAL:
        coords = np.column_stack([xs, ys])
        w = KNN.from_array(coords, k=min(k, len(values) - 1))
        w.transform = "r"
        moran_global = Moran(values, w, permutations=permutations)
        moran_i = float(moran_global.I)
        moran_p = float(moran_global.p_sim)

        moran_local = Moran_Local(values, w, permutations=permutations)
        local_sig = moran_local.p_sim < alpha
        sig_mask[rows[local_sig], cols[local_sig]] = True
        return moran_i, moran_p, sig_mask, "local_moran"

    z = (values - np.mean(values)) / (np.std(values) + 1e-8)
    local_sig = np.abs(z) > 1.96
    sig_mask[rows[local_sig], cols[local_sig]] = True
    return np.nan, np.nan, sig_mask, "zscore_fallback"

def calculate_summary(delta_combined, delta_linear, delta_nonlin, mask=None,
                      moran_i=np.nan, moran_p_value=np.nan,
                      local_significant_ratio_percent=np.nan):
    if mask is None:
        x = np.asarray(delta_linear).flatten()
        y = np.asarray(delta_combined).flatten()
        z = np.asarray(delta_nonlin).flatten()
    else:
        x = delta_linear[mask].flatten()
        y = delta_combined[mask].flatten()
        z = delta_nonlin[mask].flatten()

    valid = (~np.isnan(x)) & (~np.isnan(y)) & (~np.isnan(z))
    x, y, z = x[valid], y[valid], z[valid]

    _, p_value = wilcoxon(y, x, zero_method="wilcox", alternative="two-sided")
    coeffs = np.polyfit(x, y, 1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    r = np.corrcoef(x, y)[0, 1]
    r2 = float(r ** 2)
    rmse = float(np.sqrt(np.mean((y - x) ** 2)))

    return SummaryStats(
        mean_nonlin=float(np.nanmean(z)),
        std_nonlin=float(np.nanstd(z)),
        median_nonlin=float(np.nanmedian(z)),
        q25_nonlin=float(np.nanpercentile(z, 25)),
        q75_nonlin=float(np.nanpercentile(z, 75)),
        min_nonlin=float(np.nanmin(z)),
        max_nonlin=float(np.nanmax(z)),
        positive_area_ratio_percent=float(np.sum(z > 0) / len(z) * 100.0),
        negative_area_ratio_percent=float(np.sum(z < 0) / len(z) * 100.0),
        wilcoxon_p_value=float(p_value),
        slope_combined_vs_linear=slope,
        intercept_combined_vs_linear=intercept,
        r2_combined_vs_linear=r2,
        rmse_combined_vs_linear=rmse,
        max_combined=float(np.nanmax(y)),
        max_linear=float(np.nanmax(x)),
        moran_i=float(moran_i) if moran_i is not None else np.nan,
        moran_p_value=float(moran_p_value) if moran_p_value is not None else np.nan,
        local_significant_ratio_percent=float(local_significant_ratio_percent) if local_significant_ratio_percent is not None else np.nan,
        mean_combined=float(np.nanmean(y)),
        mean_linear=float(np.nanmean(x)),
        median_combined=float(np.nanmedian(y)),
        median_linear=float(np.nanmedian(x)),
        q25_combined=float(np.nanpercentile(y, 25)),
        q25_linear=float(np.nanpercentile(x, 25)),
        q75_combined=float(np.nanpercentile(y, 75)),
        q75_linear=float(np.nanpercentile(x, 75)),
        min_combined=float(np.nanmin(y)),
        min_linear=float(np.nanmin(x)),
        n_valid_pixels=int(len(z)),
    )

# ET and streamflow loaders
def load_et_effects(inside_mask):
    s1 = load_mean_array(ET_FILES[1])
    s2 = load_mean_array(ET_FILES[2])
    s5 = load_mean_array(ET_FILES[5])
    s6 = load_mean_array(ET_FILES[6])
    s8 = load_mean_array(ET_FILES[8])

    _, _, _, combined, linear, nonlin = compute_effects(s1, s2, s5, s6, s8)
    combined = np.where(inside_mask, combined, np.nan)
    linear = np.where(inside_mask, linear, np.nan)
    nonlin = np.where(inside_mask, nonlin, np.nan)
    return combined, linear, nonlin


def load_q_effects(output_csv_dir):
    os.makedirs(output_csv_dir, exist_ok=True)

    q_combined_all = []
    q_linear_all = []
    q_nonlin_all = []

    for fn in os.listdir(Q_DIR):
        if not fn.lower().endswith(".csv"):
            continue

        fp = os.path.join(Q_DIR, fn)
        df = pd.read_csv(fp)

        required_cols = ["case1", "case2", "case5", "case6", "case8"]
        for c in required_cols:
            if c not in df.columns:
                raise ValueError(f"{fn} missing required column: {c}")

        df["Q_combined"] = df["case8"] - df["case2"]
        df["Q_linear"] = (
            (df["case1"] - df["case2"])
            + (df["case5"] - df["case2"])
            + (df["case6"] - df["case2"])
        )
        df["Q_nonlin"] = df["Q_combined"] - df["Q_linear"]

        df.to_csv(os.path.join(output_csv_dir, fn), index=False)

        q_combined_all.append(df["Q_combined"].values.astype(float))
        q_linear_all.append(df["Q_linear"].values.astype(float))
        q_nonlin_all.append(df["Q_nonlin"].values.astype(float))

    if len(q_combined_all) == 0:
        raise FileNotFoundError(f"No CSV files found in {Q_DIR}")

    q_combined = np.concatenate(q_combined_all)
    q_linear = np.concatenate(q_linear_all)
    q_nonlin = np.concatenate(q_nonlin_all)
    return q_combined, q_linear, q_nonlin

# Plotting functions
def add_short_bottom_colorbar(fig, ax, im, label, ticks, ticklabels=None):
    cax = inset_axes(
        ax,
        width="45%", height="6%",
        loc="lower right",
        bbox_to_anchor=(0, -0.16, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_ticks(ticks)
    if ticklabels is not None:
        cbar.set_ticklabels(ticklabels)
    ax.text(0.10, -0.15, label, transform=ax.transAxes, ha="left", va="center", fontsize=12)
    return cbar

def plot_scatter_on_ax(ax, delta_combined, delta_linear, mask, summary):
    x = delta_linear[mask].flatten()
    y = delta_combined[mask].flatten()
    valid = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[valid], y[valid]
    x_plot, y_plot = sample_xy(x, y, n=D_PLOT_MAX_POINTS, seed=42)

    ax.scatter(x_plot, y_plot, s=8, alpha=0.30, color="#5b8fd1", edgecolors="none", label="Pixels")

    xmin, xmax = -4, 6
    line_x = np.array([xmin, xmax])
    ax.plot(line_x, line_x, "r--", linewidth=1.5, label="1:1 line")
    y_fit = summary.slope_combined_vs_linear * line_x + summary.intercept_combined_vs_linear
    ax.plot(line_x, y_fit, "k-", linewidth=1.4, label="Fitted line")

    max_show = max(summary.max_combined, summary.max_linear)
    text_str = (
        f"slope = {summary.slope_combined_vs_linear:.3f}\n"
        f"R² = {summary.r2_combined_vs_linear:.3f}\n"
        f"RMSE = {summary.rmse_combined_vs_linear:.3f} m\n"
        f"max = {max_show:.3f} m"
    )
    ax.text(0.03, 0.97, text_str, transform=ax.transAxes,
            va="top", ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(xmin, xmax)
    ax.set_xlabel("ΔWTD_linear (m)")
    ax.set_ylabel("ΔWTD_combined (m)")
    ax.set_title("(d) ΔWTD_combined vs ΔWTD_linear")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

def plot_dual_violin_single_axis(ax, combined, linear, xlabel, title="",
                                 unit_text="", mean_box_fs=11, width=0.20,
                                 yticks=None, ylim=None, show_title=False, show_mean_box=True):
    c = _safe_array(combined)
    l = _safe_array(linear)
    vals = np.concatenate([c, l])
    q1 = np.percentile(vals, 1)
    q99 = np.percentile(vals, 99)
    yr = q99 - q1
    if yr == 0:
        yr = max(abs(q99), 1.0)
    y_min_auto = q1 - yr * 0.15
    y_max_auto = q99 + yr * 0.15

    if ylim is None:
        y_min, y_max = y_min_auto, y_max_auto
    else:
        y_min, y_max = ylim

    kde_c = gaussian_kde(c, bw_method=0.18)
    y_grid = np.linspace(y_min, y_max, 800)
    dens_c = kde_c(y_grid)
    dens_c = dens_c / dens_c.max() * width

    ax.fill_betweenx(
        y_grid, 1 - dens_c, 1,
        facecolor="#bdbdbd", edgecolor="0.35",
        linewidth=1.0, alpha=0.85, zorder=2
    )

    kde_l = gaussian_kde(l, bw_method=0.18)
    dens_l = kde_l(y_grid)
    dens_l = dens_l / dens_l.max() * width

    ax.fill_betweenx(
        y_grid, 1, 1 + dens_l,
        facecolor="#fb6a4a", edgecolor="0.35",
        linewidth=1.0, alpha=0.85, zorder=2
    )

    mean_c = np.mean(c)
    q25_c = np.percentile(c, 25)
    q50_c = np.percentile(c, 50)
    q75_c = np.percentile(c, 75)

    mean_l = np.mean(l)
    q25_l = np.percentile(l, 25)
    q50_l = np.percentile(l, 50)
    q75_l = np.percentile(l, 75)

    box_w = width * 0.18
    ax.add_patch(plt.Rectangle(
        (1 - box_w, q25_c), box_w, q75_c - q25_c,
        facecolor="white", edgecolor="black",
        linewidth=0.9, alpha=0.95, zorder=5
    ))
    ax.add_patch(plt.Rectangle(
        (1, q25_l), box_w, q75_l - q25_l,
        facecolor="white", edgecolor="black",
        linewidth=0.9, alpha=0.95, zorder=5
    ))

    def _interp_width(yv, y_arr, dens_arr):
        return np.interp(yv, y_arr, dens_arr)

    for yv in [q75_c, q50_c, q25_c]:
        wc = _interp_width(yv, y_grid, dens_c)
        ax.plot([1 - wc, 1], [yv, yv], color="white", linestyle="--", linewidth=1.2, zorder=6)

    for yv in [q75_l, q50_l, q25_l]:
        wl = _interp_width(yv, y_grid, dens_l)
        ax.plot([1, 1 + wl], [yv, yv], color="white", linestyle="--", linewidth=1.2, zorder=6)

    for yv, label in zip([q75_c, q50_c, q25_c], ["Q75", "Q50", "Q25"]):
        wc = _interp_width(yv, y_grid, dens_c)
        x_text = max(0.70, 1 - wc - 0.02)
        ax.text(x_text, yv, f"{yv:.3f}", va="center", ha="right",
                fontsize=9.0, fontweight="bold", color="0.20", zorder=7, clip_on=True)

    for yv, label in zip([q75_l, q50_l, q25_l], ["Q75", "Q50", "Q25"]):
        wl = _interp_width(yv, y_grid, dens_l)
        x_text = min(1.30, 1 + wl + 0.02)
        ax.text(x_text, yv, f"{yv:.3f}", va="center", ha="left",
                fontsize=9.0, fontweight="bold", color="0.20", zorder=7, clip_on=True)

    ax.set_xlim(0.60, 1.40)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([1])
    ax.set_xticklabels([xlabel])
    ax.set_ylabel("")

    if yticks is not None:
        ax.set_yticks(yticks)
    if show_title:
        ax.set_title(title, fontsize=13, pad=10)
    ax.grid(axis="y", alpha=0.25)

    if show_mean_box:
        ax.text(
            0.50, 0.97,
            f"mean_com = {mean_c:.3f}\nmean_lin = {mean_l:.3f}",
            transform=ax.transAxes, va="top", ha="center",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
            fontsize=mean_box_fs
        )

def plot_nonlin_single_axis(ax, nonlin, xlabel, title="",
                            unit_text="", mean_box_fs=11,
                            yticks=None, ylim=None, show_title=False, show_mean_box=True):
    n = _safe_array(nonlin)
    if len(n) == 0:
        return

    q1 = np.percentile(n, 1)
    q99 = np.percentile(n, 99)
    yr = q99 - q1
    if yr == 0:
        yr = max(abs(q99), 1.0)
    y_min_auto = q1 - yr * 0.15
    y_max_auto = q99 + yr * 0.15

    if ylim is None:
        y_min, y_max = y_min_auto, y_max_auto
    else:
        y_min, y_max = ylim

    parts = ax.violinplot(
        [n], positions=[1], widths=0.82,
        points=300, bw_method=0.18,
        showmeans=True, showmedians=True, showextrema=False
    )
    for body in parts["bodies"]:
        body.set_alpha(0.60)
        body.set_facecolor("#8fd19e")
        body.set_edgecolor("0.35")
        body.set_linewidth(0.8)

    if "cmeans" in parts:
        parts["cmeans"].set_color("#2ca25f")
        parts["cmeans"].set_linewidth(1.5)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)

    ax.boxplot(
        [n], positions=[1], widths=0.14, patch_artist=True,
        boxprops=dict(facecolor="white", alpha=0.95),
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
        showfliers=False,
    )

    ax.set_xticks([1])
    ax.set_xticklabels([xlabel])
    ax.set_ylabel("")
    ax.set_ylim(y_min, y_max)

    if yticks is not None:
        ax.set_yticks(yticks)
    if show_title:
        ax.set_title(title, fontsize=13, pad=10)
    ax.grid(axis="y", alpha=0.25)

    mean_n = np.mean(n)
    std_n = np.std(n)
    pos_ratio = np.sum(n > 0) / len(n) * 100
    neg_ratio = np.sum(n < 0) / len(n) * 100

    if show_mean_box:
        ax.text(
            0.50, 0.97,
            f"mean = {mean_n:.3f}\nstd = {std_n:.3f}\npositive = {pos_ratio:.2f}%\nnegative = {neg_ratio:.2f}%",
            transform=ax.transAxes, va="top", ha="center",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
            fontsize=mean_box_fs
        )

# Main figure
def plot_main_figure(delta_combined, delta_linear, delta_nonlin, mask,
                     summary, gdf, out_png, sig_mask=None,
                     et_combined=None, et_linear=None, et_nonlin=None,
                     q_combined=None, q_linear=None, q_nonlin=None):
    fig = plt.figure(figsize=(22, 11.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], hspace=0.30, wspace=0.20)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])

    gs_e = gs[1, 1].subgridspec(1, 3, wspace=0.26)
    ax5_1 = fig.add_subplot(gs_e[0, 0])
    ax5_2 = fig.add_subplot(gs_e[0, 1])
    ax5_3 = fig.add_subplot(gs_e[0, 2])

    gs_f = gs[1, 2].subgridspec(1, 3, wspace=0.26)
    ax6_1 = fig.add_subplot(gs_f[0, 0])
    ax6_2 = fig.add_subplot(gs_f[0, 1])
    ax6_3 = fig.add_subplot(gs_f[0, 2])

    pos_e = ax5_2.get_position()
    fig.text(pos_e.x0 + pos_e.width / 2, pos_e.y1 + 0.006,
             "(e) Combined vs linear responses", ha="center", va="bottom", fontsize=14)
    pos_f = ax6_2.get_position()
    fig.text(pos_f.x0 + pos_f.width / 2, pos_f.y1 + 0.006,
             "(f) Nonlinear residual distributions", ha="center", va="bottom", fontsize=14)

    im1 = draw_map(ax1, delta_combined, "(a) ΔWTD_combined", "RdBu", VMIN_DELTA, VMAX_DELTA, gdf)
    add_short_bottom_colorbar(fig, ax1, im1, "ΔWTD_combined (m)", ticks=[-0.5, 0, 0.5], ticklabels=["-0.5", "0", "0.5"])

    im2 = draw_map(ax2, delta_linear, "(b) ΔWTD_linear", "RdBu", VMIN_DELTA, VMAX_DELTA, gdf)
    add_short_bottom_colorbar(fig, ax2, im2, "ΔWTD_linear (m)", ticks=[-0.5, 0, 0.5], ticklabels=["-0.5", "0", "0.5"])

    im3 = draw_map(ax3, delta_nonlin, "(c) ΔWTD_nonlin", "RdBu_r", VMIN_NONLIN, VMAX_NONLIN, gdf)
    add_short_bottom_colorbar(fig, ax3, im3, "ΔWTD_nonlin (m)", ticks=[-0.1, 0, 0.1], ticklabels=["-0.1", "0", "0.1"])

    plot_scatter_on_ax(ax4, delta_combined, delta_linear, mask, summary)

    plot_dual_violin_single_axis(
        ax5_1,
        delta_combined[mask].flatten(),
        delta_linear[mask].flatten(),
        xlabel="ΔWTD (m)", title="", mean_box_fs=12, width=0.20,
        yticks=[-0.4, -0.2, 0, 0.2, 0.4], ylim=(-0.4, 0.4),
        show_title=False, show_mean_box=True
    )

    plot_dual_violin_single_axis(
        ax5_2,
        et_combined.flatten(),
        et_linear.flatten(),
        xlabel="ΔET (mm day$^{-1}$)", title="", mean_box_fs=12, width=0.20,
        yticks=[-0.2, -0.1, 0, 0.1, 0.2], ylim=(-0.2, 0.2),
        show_title=False, show_mean_box=True
    )

    plot_dual_violin_single_axis(
        ax5_3,
        q_combined, q_linear,
        xlabel="ΔQ (m$^3$ s$^{-1}$)", title="", mean_box_fs=12, width=0.20,
        yticks=[-4, -2, 0, 2, 4], ylim=(-4, 4),
        show_title=False, show_mean_box=True
    )

    plot_nonlin_single_axis(
        ax6_1,
        delta_nonlin[mask].flatten(),
        xlabel="WTD_nonlinear (m)", title="", mean_box_fs=12,
        yticks=[-0.2, -0.1, 0, 0.1, 0.2], ylim=(-0.2, 0.2),
        show_title=False, show_mean_box=True
    )

    plot_nonlin_single_axis(
        ax6_2,
        et_nonlin.flatten(),
        xlabel="ET_nonlinear (mm day$^{-1}$)", title="", mean_box_fs=12,
        yticks=[-0.1, 0, 0.1], ylim=(-0.1, 0.1),
        show_title=False, show_mean_box=True
    )

    plot_nonlin_single_axis(
        ax6_3,
        q_nonlin,
        xlabel="Q_nonlinear (m$^3$ s$^{-1}$)", title="", mean_box_fs=12,
        yticks=[-1.0, -0.5, 0, 0.5, 1.0], ylim=(-1.0, 1.0),
        show_title=False, show_mean_box=True
    )

    plt.savefig(out_png, dpi=600)
    plt.close()

# Main workflow
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tif_dir = os.path.join(OUTPUT_DIR, "tif")
    fig_dir = os.path.join(OUTPUT_DIR, "fig")
    csv_dir = os.path.join(OUTPUT_DIR, "Q_csv_with_added_columns")
    os.makedirs(tif_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    print("=" * 88)
    print("Running three-factor additivity analysis")
    print("=" * 88)

    gdf = load_boundary()

    print("\nLoading WTD scenarios...")
    s1 = load_mean_array(SCENARIO_FILES[1])
    s2 = load_mean_array(SCENARIO_FILES[2])
    s5 = load_mean_array(SCENARIO_FILES[5])
    s6 = load_mean_array(SCENARIO_FILES[6])
    s8 = load_mean_array(SCENARIO_FILES[8])

    if not (s1.shape == s2.shape == s5.shape == s6.shape == s8.shape):
        raise ValueError("Scenario arrays must have the same shape.")

    inside_mask = build_inside_mask(s1.shape, gdf)
    print(f"Boundary pixels: {inside_mask.sum()} / {inside_mask.size} "
          f"({inside_mask.sum() / inside_mask.size * 100:.2f}%)")

    mask = (
        inside_mask
        & (~np.isnan(s1))
        & (~np.isnan(s2))
        & (~np.isnan(s5))
        & (~np.isnan(s6))
        & (~np.isnan(s8))
    )
    print(f"Valid WTD pixels: {int(np.sum(mask))}")

    e_a, e_b, e_c, delta_combined, delta_linear, delta_nonlin = compute_effects(
        s1, s2, s5, s6, s8
    )
    e_a = np.where(mask, e_a, np.nan)
    e_b = np.where(mask, e_b, np.nan)
    e_c = np.where(mask, e_c, np.nan)
    delta_combined = np.where(mask, delta_combined, np.nan)
    delta_linear = np.where(mask, delta_linear, np.nan)
    delta_nonlin = np.where(mask, delta_nonlin, np.nan)

    moran_i, moran_p, sig_mask, sig_method = build_significance_mask(delta_nonlin, mask)
    local_significant_ratio = float(np.sum(sig_mask) / np.sum(mask) * 100.0) if np.sum(mask) > 0 else np.nan

    summary = calculate_summary(
        delta_combined, delta_linear, delta_nonlin, mask,
        moran_i=moran_i, moran_p_value=moran_p,
        local_significant_ratio_percent=local_significant_ratio,
    )

    print("\nLoading ET scenarios...")
    et_combined, et_linear, et_nonlin = load_et_effects(inside_mask)
    et_summary = calculate_summary(et_combined, et_linear, et_nonlin, mask=mask)

    print("\nLoading streamflow CSV files...")
    q_combined, q_linear, q_nonlin = load_q_effects(csv_dir)
    q_summary = calculate_summary(q_combined, q_linear, q_nonlin, mask=None)

    if SAVE_TIF:
        save_tif(e_a, os.path.join(tif_dir, "E_A_vegetation.tif"))
        save_tif(e_b, os.path.join(tif_dir, "E_B_irrigation.tif"))
        save_tif(e_c, os.path.join(tif_dir, "E_C_coal.tif"))
        save_tif(delta_combined, os.path.join(tif_dir, "delta_WTD_combined.tif"))
        save_tif(delta_linear, os.path.join(tif_dir, "delta_WTD_linear.tif"))
        save_tif(delta_nonlin, os.path.join(tif_dir, "delta_WTD_nonlin.tif"))
        save_tif(np.asarray(et_combined, dtype=np.float32), os.path.join(tif_dir, "delta_ET_combined.tif"))
        save_tif(np.asarray(et_linear, dtype=np.float32), os.path.join(tif_dir, "delta_ET_linear.tif"))
        save_tif(np.asarray(et_nonlin, dtype=np.float32), os.path.join(tif_dir, "delta_ET_nonlin.tif"))
        save_tif(sig_mask.astype(np.float32), os.path.join(tif_dir, "delta_WTD_nonlin_significant_mask.tif"))

    print("\nDrawing figure...")
    plot_main_figure(
        delta_combined, delta_linear, delta_nonlin, mask,
        summary, gdf,
        os.path.join(fig_dir, "Figure1_full_three_factor_additivity.png"),
        sig_mask=sig_mask,
        et_combined=et_combined,
        et_linear=et_linear,
        et_nonlin=et_nonlin,
        q_combined=q_combined,
        q_linear=q_linear,
        q_nonlin=q_nonlin,
    )

    summary_dict = {
        "WTD": asdict(summary),
        "ET": asdict(et_summary),
        "Q": asdict(q_summary),
        "formula": {
            "reference_scenario": "S2 = (A0, B0, C0)",
            "WTD/ET_first_order_components": "A=S1-S2, B=S5-S2, C=S6-S2",
            "WTD/ET_linear": "(S1-S2) + (S5-S2) + (S6-S2)",
            "WTD/ET_combined": "S8-S2",
            "WTD/ET_nonlinear": "(S8-S2) - [(S1-S2)+(S5-S2)+(S6-S2)]",
            "Q_combined": "case8 - case2",
            "Q_linear": "(case1-case2) + (case5-case2) + (case6-case2)",
            "Q_nonlinear": "Q_combined - Q_linear",
        },
        "significance_method": sig_method,
        "region": "MUUS boundary (inside only)",
    }

    with open(os.path.join(OUTPUT_DIR, "summary_4_4_1_full_three_factor.json"), "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, ensure_ascii=False, indent=2)

    print("\nAll processing completed.")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nScript failed:")
        traceback.print_exc()
