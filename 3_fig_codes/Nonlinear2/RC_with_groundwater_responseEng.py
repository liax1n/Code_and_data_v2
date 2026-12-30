# -*- coding: utf-8 -*-
"""
Factorial WTD attribution (Section 4.4.2) and groundwater-response classification.

Use common valid cells within the MUUS boundary across all eight scenarios.
Calculate standard main and interaction effects, background dependence,
omission RMS, metric sensitivity, and dominant effects.
Export response classes and Figure 16 using the current-run results.
Legacy effects are retained for metric sensitivity only.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle

import rasterio
from rasterio.transform import from_origin, from_bounds
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.ndimage import generic_filter

import geopandas as gpd


# 0. Basic settings
plt.rcParams["font.family"] = "Arial"

# Boundary shapefile
possible_boundary_paths = [
    os.path.join("boundary", "MUUS.shp"),
    r"./0_basemap/boundary_WGS.shp",
    r"./0_basemap/boundary.shp",
    r"./boundary_WGS.shp",
    r"./boundary.shp",
]
boundary_shp = next(
    (p for p in possible_boundary_paths if os.path.exists(p)),
    possible_boundary_paths[0],
)

# 0.0 Font size settings
# Global font increment.
FONT_INCREMENT = 3
FONT_PANEL = 16 - 1 + FONT_INCREMENT
FONT_TITLE = 15 - 1 + FONT_INCREMENT
FONT_AXIS_LABEL = 14 - 1 + FONT_INCREMENT
FONT_TICK = 14 - 1 + FONT_INCREMENT
FONT_LEGEND = 15 - 1 + FONT_INCREMENT
FONT_TEXT = 13 - 1 + FONT_INCREMENT
FONT_BOX_TITLE = 13 - 1 + FONT_INCREMENT
FONT_BOX_TEXT = 11 - 1 + FONT_INCREMENT
FONT_STACK_TEXT = 12 - 1 + FONT_INCREMENT
FONT_BAR_TEXT = 12 - 1 + FONT_INCREMENT
# Input and output folders
npy_dir = r"../../2_codes_and_outputs/1_WTD_daily"

tif_dir = r"./RC/1_WTD_tif"
effect_tif_dir = r"./RC/4_4_2_effect_tif_standard"
fig_dir = r"./RC/4_4_2_figures_standard"
result_dir = r"./RC/4_4_2_results_standard"

os.makedirs(tif_dir, exist_ok=True)
os.makedirs(effect_tif_dir, exist_ok=True)
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# Irrigation mask settings
irrigation_file = r"./0_driver_csv/2_Irrigation_intensity.csv"
IRRIGATION_MASK_THRESHOLD = 0.0

# Geographic extent
lon_min, lon_max = 107.3, 110.6
lat_min, lat_max = 37.4, 39.4
extent = [lon_min, lon_max, lat_min, lat_max]

FLIP_Y = False
NODATA = -9999.0

# 0.1 Dominant effect filtering parameters
USE_PERCENTILE_THRESHOLD = False
DOMINANT_ABS_THRESHOLD = 0.05
DOMINANT_PERCENTILE = 60
DOMINANT_RATIO_THRESHOLD = 1.20

APPLY_MAJORITY_FILTER = True
MAJORITY_FILTER_SIZE = 3

# Three-panel figure and dominance diagnostics.
# RMS display intervals only; raw values are unchanged.
RMS_COLOR_LEVELS = (0.0, 0.01, 0.025, 0.05, 0.10, 0.20)
RMS_MAP_COLORS = ("#E3EDF3", "#B3D5E7", "#6BAED6", "#2879B0", "#084B7C")
RMS_OVER_COLOR = "#042B4A"
DIAGNOSTIC_THRESHOLDS_M = (0.01, 0.025, 0.05, 0.10)
DO_SPATIAL_SENSITIVITY = True
N_BOOTSTRAP = 1000
BOOTSTRAP_RANDOM_SEED = 42
BLOCK_SIZES = (5, 10, 20)
FIGURE_DPI = 300


# 0.3 Groundwater-response classification / Fig. 16 settings
# Use current-run WTD, D, R, and dominant effects.
# External inputs: mining Gi* and context drivers.
RUN_RESPONSE_CLASSIFICATION = True
PLOT_RESPONSE_FIGURE = True  # False: export classification/audit only
MINING_GISTAR_TIF = r"./0_input/mining_GiStar_pvalue_numeric.tif"
# "confidence": positive confidence codes >=90; negative cold-spot codes are not selected.
# "hotspot_pvalue": p<=0.10 ONLY for a verified hotspot-specific p-value raster.
MINING_GISTAR_ENCODING = "hotspot_pvalue"
ALLOW_GISTAR_NEAREST_REPROJECT = False  # fail on grid mismatch unless explicitly changed

RESPONSE_D_THRESHOLD = 0.05
RESPONSE_R_THRESHOLD = 0.02
RESPONSE_COMPENSATED_D_MAX = 0.10
RESPONSE_MODE_SIZE = 3
RESPONSE_MIN_PATCH_PIXELS = 9
RESPONSE_CLOSING_ITER = 1
RESPONSE_EXPAND_ITER = 1

RESPONSE_VEGETATION_FILE = r"./0_driver_csv/1_Vegetation_restoration_intensity.csv"
RESPONSE_MINING_SITES_FILE = r"./0_driver_csv/mine_production_selected_data.csv"
RESPONSE_DRIVER_FLIP_Y = False
# None: calculate mine distances in EPSG:32649 (km).
# Alternatively, use a verified distance raster (km).
RESPONSE_DISTANCE_SOURCE_TIF = None
RESPONSE_B3_LOWER_THRESHOLD = None  # None: median of positive Delta LAI within MUUS
RESPONSE_B3_PERCENTILE = 50.0
RESPONSE_FIGURE_DPI = 300


def read_boundary_wgs(boundary_path):
    if not os.path.exists(boundary_path):
        raise FileNotFoundError(
            f"Cannot find boundary shapefile:\n{boundary_path}"
        )

    boundary = gpd.read_file(boundary_path)

    if boundary.crs is None:
        raise ValueError("Boundary CRS is missing; assign the verified source CRS before running.")

    boundary_wgs = boundary.to_crs("EPSG:4326")
    return boundary_wgs


def build_inside_mask(shape, gdf):
    ny, nx = shape
    if gdf is None:
        return np.ones(shape, dtype=bool)

    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, nx, ny)
    gdf_wgs = gdf.copy()
    if gdf_wgs.crs is not None and str(gdf_wgs.crs) != "EPSG:4326":
        gdf_wgs = gdf_wgs.to_crs("EPSG:4326")

    inside = rasterize(
        [(geom, 1) for geom in gdf_wgs.geometry],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    ).astype(bool)
    return inside


# 1. Scenario file mapping
scenario_files = {
    "S1": "S1_WTD_daily.npy",
    "S2": "S2_WTD_daily.npy",
    "S3": "S3_WTD_daily.npy",
    "S4": "S4_WTD_daily.npy",
    "S5": "S5_WTD_daily.npy",
    "S6": "S6_WTD_daily.npy",
    "S7": "S7_WTD_daily.npy",
    "S8": "S8_WTD_daily.npy",
}


# 2. Helper functions
def read_npy_as_annual_mean(path):
    arr = np.load(path, mmap_mode="r")
    print(f"Reading {os.path.basename(path)} | original shape = {arr.shape}")
    if arr.ndim != 3 or arr.shape[0] != 365:
        raise ValueError(f"Expected (365, ny, nx), got {arr.shape}: {path}")
    total = np.zeros(arr.shape[1:], dtype=np.float64)
    complete = np.ones(arr.shape[1:], dtype=bool)
    for start in range(0, 365, 32):
        chunk = np.asarray(arr[start:start+32], dtype=np.float64)
        ok = np.isfinite(chunk) & (chunk != NODATA)
        complete &= np.all(ok, axis=0)
        total += np.sum(np.where(ok, chunk, 0.0), axis=0)
    annual = total / 365.0
    annual[~complete] = np.nan

    if FLIP_Y:
        annual = np.flipud(annual)

    return annual.astype(np.float64)


def read_irrigation_grid(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        irr = pd.read_csv(path, header=None).values.astype(np.float32)
    elif ext == ".npy":
        irr = np.load(path).astype(np.float32)
        irr[~np.isfinite(irr)] = np.nan
        if irr.ndim == 2:
            pass
        elif irr.ndim > 2:
            axes_to_mean = tuple(range(irr.ndim - 2))
            irr = np.nanmean(irr, axis=axes_to_mean)
        else:
            raise ValueError(f"Unsupported irrigation npy dimension: {irr.ndim}")
    elif ext in [".tif", ".tiff"]:
        with rasterio.open(path) as src:
            irr = src.read(1).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                irr[irr == nodata] = np.nan
    else:
        raise ValueError(f"Unsupported irrigation file type: {ext}")

    irr[~np.isfinite(irr)] = np.nan

    if FLIP_Y:
        irr = np.flipud(irr)

    return irr


def make_transform(array_2d):
    ny, nx = array_2d.shape
    pixel_width = (lon_max - lon_min) / nx
    pixel_height = (lat_max - lat_min) / ny
    return from_origin(lon_min, lat_max, pixel_width, pixel_height)


def save_tif(array_2d, out_tif, crs="EPSG:4326"):
    arr = array_2d.copy().astype(np.float32)
    arr_out = np.where(np.isfinite(arr), arr, NODATA).astype(np.float32)

    transform = make_transform(arr_out)
    ny, nx = arr_out.shape

    with rasterio.open(
        out_tif, "w", driver="GTiff",
        height=ny, width=nx, count=1, dtype="float32",
        crs=crs, transform=transform, nodata=NODATA, compress="lzw"
    ) as dst:
        dst.write(arr_out, 1)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def draw_panel_label(ax, label, x=0.015, y=0.98, fontsize=FONT_PANEL):
    ax.text(x, y, label, transform=ax.transAxes,
            ha="left", va="top", fontsize=fontsize, fontweight="bold")


def majority_filter_class_map(class_map, size=3, preserve_codes=None):
    if preserve_codes is None:
        preserve_codes = []

    arr = class_map.copy()
    out = arr.copy()
    pad = size // 2
    padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=np.nan)
    ny, nx = arr.shape

    for i in range(ny):
        for j in range(nx):
            center_val = arr[i, j]
            if not np.isfinite(center_val):
                continue
            if int(center_val) in preserve_codes:
                continue

            window = padded[i:i + size, j:j + size].ravel()
            window = window[np.isfinite(window)]
            if window.size == 0:
                continue

            vals, counts = np.unique(window.astype(int), return_counts=True)
            out[i, j] = vals[np.argmax(counts)]

    return out


def compute_contribution(effects_dict, effect_order):
    abs_sums = {name: np.nansum(np.abs(effects_dict[name])) for name in effect_order}
    total_abs_sum = np.sum(list(abs_sums.values()))

    if total_abs_sum == 0 or not np.isfinite(total_abs_sum):
        raise ValueError("Total absolute effect sum is zero or invalid.")

    contrib = {name: 100.0 * abs_sums[name] / total_abs_sum for name in effect_order}

    main_abs = abs_sums["A"] + abs_sums["B"] + abs_sums["C"]
    inter_abs = abs_sums["AB"] + abs_sums["AC"] + abs_sums["BC"] + abs_sums["ABC"]

    group_contrib = {
        "Main effects": 100.0 * main_abs / total_abs_sum,
        "Interaction effects": 100.0 * inter_abs / total_abs_sum
    }

    return abs_sums, contrib, group_contrib


def set_degree_ticks(ax):
    xticks = np.arange(np.ceil(lon_min), np.floor(lon_max) + 1, 1)
    yticks = np.arange(np.ceil(lat_min), np.floor(lat_max) + 1, 1)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{int(x)}°E" for x in xticks], fontsize=FONT_TICK)
    ax.set_yticklabels([f"{int(y)}°N" for y in yticks], fontsize=FONT_TICK)


# 3. Read scenarios and export annual WTD GeoTIFFs
print("\nStep 1: Read npy and export annual WTD GeoTIFFs")

scenario_data = {}
for scen, fname in scenario_files.items():
    fpath = os.path.join(npy_dir, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(
            f"\nCannot find file for {scen}:\n{fpath}\n\n"
            f"Please check scenario_files setting."
        )

    annual_wtd = read_npy_as_annual_mean(fpath)
    scenario_data[scen] = annual_wtd

    out_tif = os.path.join(tif_dir, f"{scen}_annual_WTD.tif")
    save_tif(annual_wtd, out_tif)

    print(
        f"{scen}: shape={annual_wtd.shape}, "
        f"mean={np.nanmean(annual_wtd):.4f}, "
        f"min={np.nanmin(annual_wtd):.4f}, "
        f"max={np.nanmax(annual_wtd):.4f}"
    )

shapes = [v.shape for v in scenario_data.values()]
if len(set(shapes)) != 1:
    raise ValueError(f"Scenario arrays have different shapes: {shapes}")

ny, nx = shapes[0]
print(f"\nAll scenarios have same shape: ny={ny}, nx={nx}")

# 3.1 Read irrigation intensity and define irrigation mask
print("\nStep 1.1: Read irrigation intensity and define irrigation mask")

if os.path.exists(irrigation_file):
    irrigation_grid = read_irrigation_grid(irrigation_file)
    if irrigation_grid.shape != shapes[0]:
        raise ValueError("Irrigation grid and WTD shapes differ.")
else:
    print("Optional irrigation grid absent; attribution uses the common full-domain mask.")
    irrigation_grid = np.zeros(shapes[0], dtype=np.float64)

# 3.2 Read boundary shapefile and build inside mask
print("\nStep 1.2: Read boundary shapefile")

boundary_wgs = read_boundary_wgs(boundary_shp)
print(f"Boundary CRS: {boundary_wgs.crs}")

inside_mask = build_inside_mask((ny, nx), boundary_wgs)
print(f"Boundary pixels: {inside_mask.sum()} / {inside_mask.size} "
      f"({inside_mask.sum() / inside_mask.size * 100:.2f}%)")

common_mask = inside_mask & np.all(
    np.stack([np.isfinite(v) for v in scenario_data.values()]), axis=0)
if not common_mask.any():
    raise ValueError("No common valid cells with all 365 days in all eight scenarios.")
for scen in scenario_data:
    scenario_data[scen] = np.where(common_mask, scenario_data[scen], np.nan)
    save_tif(scenario_data[scen], os.path.join(tif_dir, f"{scen}_annual_WTD.tif"))
save_csv(pd.DataFrame([{"inside_cells": int(inside_mask.sum()),
    "common_complete_cells": int(common_mask.sum()), "days": 365}]),
    os.path.join(result_dir, "00_input_audit.csv"))

irrigation_valid_mask = inside_mask & np.isfinite(irrigation_grid)
irrigation_area_mask = irrigation_valid_mask & (irrigation_grid > IRRIGATION_MASK_THRESHOLD)

print(f"Irrigation mask threshold = {IRRIGATION_MASK_THRESHOLD}")
print(f"Irrigated pixels (inside MUUS) = {np.sum(irrigation_area_mask)}")
print(
    f"Irrigated area percent among valid irrigation pixels = "
    f"{100.0 * np.sum(irrigation_area_mask) / np.sum(irrigation_valid_mask):.2f}%"
)

save_tif(irrigation_grid, os.path.join(effect_tif_dir, "irrigation_intensity.tif"))
save_tif(
    np.where(irrigation_area_mask, 1.0, np.nan),
    os.path.join(effect_tif_dir, "irrigation_area_mask.tif")
)

# 4. Recode scenarios
print("\nStep 2: Recode scenarios")

S1 = scenario_data["S1"]
S2 = scenario_data["S2"]
S3 = scenario_data["S3"]
S4 = scenario_data["S4"]
S5 = scenario_data["S5"]
S6 = scenario_data["S6"]
S7 = scenario_data["S7"]
S8 = scenario_data["S8"]

Y000 = S2
Y100 = S1
Y010 = S5
Y001 = S6
Y110 = S3
Y101 = S4
Y011 = S7
Y111 = S8

# 5. Averaged factorial decomposition
print("\nStep 3: Averaged factorial decomposition")

A_B0C0 = Y100 - Y000
A_B1C0 = Y110 - Y010
A_B0C1 = Y101 - Y001
A_B1C1 = Y111 - Y011

B_A0C0 = Y010 - Y000
B_A1C0 = Y110 - Y100
B_A0C1 = Y011 - Y001
B_A1C1 = Y111 - Y101

C_A0B0 = Y001 - Y000
C_A1B0 = Y101 - Y100
C_A0B1 = Y011 - Y010
C_A1B1 = Y111 - Y110

A = (A_B0C0 + A_B1C0 + A_B0C1 + A_B1C1) / 4.0
B = (B_A0C0 + B_A1C0 + B_A0C1 + B_A1C1) / 4.0
C = (C_A0B0 + C_A1B0 + C_A0B1 + C_A1B1) / 4.0

AB_C0 = Y110 - Y100 - Y010 + Y000
AB_C1 = Y111 - Y101 - Y011 + Y001

AC_B0 = Y101 - Y100 - Y001 + Y000
AC_B1 = Y111 - Y110 - Y011 + Y010

BC_A0 = Y011 - Y010 - Y001 + Y000
BC_A1 = Y111 - Y110 - Y101 + Y100

AB = (AB_C0 + AB_C1) / 2.0
AC = (AC_B0 + AC_B1) / 2.0
BC = (BC_A0 + BC_A1) / 2.0

ABC = Y111 - Y110 - Y101 - Y011 + Y100 + Y010 + Y001 - Y000

combined_response_S8_minus_S2 = Y111 - Y000
baseline_linear_expectation = (Y100 - Y000) + (Y010 - Y000) + (Y001 - Y000)
baseline_nonlinear_residual = combined_response_S8_minus_S2 - baseline_linear_expectation

print("Using standard effects; retaining legacy differences for sensitivity analysis.")

# 6. Store effects
effect_order = ["A", "B", "C", "AB", "AC", "BC", "ABC"]

effects = {"A": A, "B": B, "C": C, "AB": AB, "AC": AC, "BC": BC, "ABC": ABC}
# Standard two-level effects = 2 * coefficients in a centred -1/+1 model.
# Original A/B/C already use that scale. Pair differences need /2; ABC needs /4.
legacy_effects = {k: v.copy() for k, v in effects.items()}
for k in ("AB", "AC", "BC"):
    effects[k] = effects[k] / 2.0
effects["ABC"] = effects["ABC"] / 4.0
A, B, C, AB, AC, BC, ABC = (effects[k] for k in effect_order)


effect_full_names = {
    "A": "Vegetation restoration",
    "B": "Irrigation",
    "C": "Coal mining",
    "AB": "Vegetation × Irrigation",
    "AC": "Vegetation × Mining",
    "BC": "Irrigation × Mining",
    "ABC": "Vegetation × Irrigation × Mining",
}

effect_interpretation = {
    "A": "Mean of S1-S2, S3-S5, S4-S6, S8-S7",
    "B": "Mean of S5-S2, S3-S1, S7-S6, S8-S4",
    "C": "Mean of S6-S2, S4-S1, S7-S5, S8-S3",
    "AB": "Mean pair difference across C, divided by 2",
    "AC": "Mean pair difference across B, divided by 2",
    "BC": "Mean pair difference across A, divided by 2",
    "ABC": "Full third difference divided by 4",
}

conditional_effects = {
    "A_B0C0_S1_minus_S2": A_B0C0,
    "A_B1C0_S3_minus_S5": A_B1C0,
    "A_B0C1_S4_minus_S6": A_B0C1,
    "A_B1C1_S8_minus_S7": A_B1C1,
    "B_A0C0_S5_minus_S2": B_A0C0,
    "B_A1C0_S3_minus_S1": B_A1C0,
    "B_A0C1_S7_minus_S6": B_A0C1,
    "B_A1C1_S8_minus_S4": B_A1C1,
    "C_A0B0_S6_minus_S2": C_A0B0,
    "C_A1B0_S4_minus_S1": C_A1B0,
    "C_A0B1_S7_minus_S5": C_A0B1,
    "C_A1B1_S8_minus_S3": C_A1B1,
    "AB_C0": AB_C0,
    "AB_C1": AB_C1,
    "AC_B0": AC_B0,
    "AC_B1": AC_B1,
    "BC_A0": BC_A0,
    "BC_A1": BC_A1,
}

# 7. Export averaged effects and conditional effects
print("\nStep 4: Export GeoTIFFs")

for name, arr in effects.items():
    out_tif = os.path.join(effect_tif_dir, f"{name}_standard_effect.tif")
    save_tif(arr, out_tif)

    print(
        f"{name}: {effect_full_names[name]} | "
        f"mean={np.nanmean(arr):.4f}, "
        f"mean_abs={np.nanmean(np.abs(arr)):.4f}, "
        f"min={np.nanmin(arr):.4f}, "
        f"max={np.nanmax(arr):.4f}"
    )

conditional_tif_dir = os.path.join(effect_tif_dir, "conditional_effects")
os.makedirs(conditional_tif_dir, exist_ok=True)

for name, arr in conditional_effects.items():
    out_tif = os.path.join(conditional_tif_dir, f"{name}.tif")
    save_tif(arr, out_tif)

extra_maps = {
    "combined_response_S8_minus_S2": combined_response_S8_minus_S2,
    "baseline_linear_expectation": baseline_linear_expectation,
    "baseline_nonlinear_residual": baseline_nonlinear_residual,
}

for name, arr in extra_maps.items():
    out_tif = os.path.join(effect_tif_dir, f"{name}.tif")
    save_tif(arr, out_tif)

# 8. Diagnostic tables for conditional contrasts
print("\nStep 5: Diagnostic contrast statistics")


def summarize_array(name, arr):
    valid = np.isfinite(arr)
    n_valid = np.sum(valid)

    if n_valid == 0:
        return {
            "name": name, "mean": np.nan, "median": np.nan,
            "q05": np.nan, "q25": np.nan, "q75": np.nan, "q95": np.nan,
            "positive_area_percent": np.nan, "negative_area_percent": np.nan,
            "zero_area_percent": np.nan, "n_valid": 0,
        }

    return {
        "name": name,
        "mean": np.nanmean(arr),
        "median": np.nanmedian(arr),
        "q05": np.nanpercentile(arr, 5),
        "q25": np.nanpercentile(arr, 25),
        "q75": np.nanpercentile(arr, 75),
        "q95": np.nanpercentile(arr, 95),
        "positive_area_percent": 100.0 * np.sum((arr > 0) & valid) / n_valid,
        "negative_area_percent": 100.0 * np.sum((arr < 0) & valid) / n_valid,
        "zero_area_percent": 100.0 * np.sum((arr == 0) & valid) / n_valid,
        "n_valid": int(n_valid),
    }


diagnostic_records = []
key_contrasts = {
    "Vegetation effect A_B0C0: S1 - S2": A_B0C0,
    "Vegetation effect A_B1C0: S3 - S5": A_B1C0,
    "Vegetation effect A_B0C1: S4 - S6": A_B0C1,
    "Vegetation effect A_B1C1: S8 - S7": A_B1C1,
    "Irrigation effect B_A0C0: S5 - S2": B_A0C0,
    "Irrigation effect B_A1C0: S3 - S1": B_A1C0,
    "Irrigation effect B_A0C1: S7 - S6": B_A0C1,
    "Irrigation effect B_A1C1: S8 - S4": B_A1C1,
    "Mining effect C_A0B0: S6 - S2": C_A0B0,
    "Mining effect C_A1B0: S4 - S1": C_A1B0,
    "Mining effect C_A0B1: S7 - S5": C_A0B1,
    "Mining effect C_A1B1: S8 - S3": C_A1B1,
    "AB_C0: S3 - S1 - S5 + S2": AB_C0,
    "AB_C1: S8 - S4 - S7 + S6": AB_C1,
    "AC_B0: S4 - S1 - S6 + S2": AC_B0,
    "AC_B1: S8 - S3 - S7 + S5": AC_B1,
    "BC_A0: S7 - S5 - S6 + S2": BC_A0,
    "BC_A1: S8 - S3 - S4 + S1": BC_A1,
}

for name, arr in key_contrasts.items():
    diagnostic_records.append(summarize_array(name, arr))

diagnostic_df = pd.DataFrame(diagnostic_records)
diagnostic_csv = os.path.join(result_dir, "diagnostic_conditional_contrasts.csv")
save_csv(diagnostic_df, diagnostic_csv)

print(diagnostic_df)
print(f"Saved: {diagnostic_csv}")

# 9. Relative contribution analysis
print("\nStep 6: Relative contribution analysis")

effect_stack_for_valid = np.stack([effects[k] for k in effect_order], axis=0)
valid_mask = common_mask & np.all(np.isfinite(effect_stack_for_valid), axis=0)

abs_sums, contrib, group_contrib = compute_contribution(effects, effect_order)

main_contrib = group_contrib["Main effects"]
interaction_contrib = group_contrib["Interaction effects"]

contrib_df = pd.DataFrame({
    "effect": effect_order,
    "full_name": [effect_full_names[k] for k in effect_order],
    "definition": [effect_interpretation[k] for k in effect_order],
    "sum_abs_effect": [abs_sums[k] for k in effect_order],
    "relative_contribution_percent": [contrib[k] for k in effect_order],
    "mean_effect": [np.nanmean(effects[k]) for k in effect_order],
    "mean_abs_effect": [np.nanmean(np.abs(effects[k])) for k in effect_order],
    "median_effect": [np.nanmedian(effects[k]) for k in effect_order],
    "positive_area_percent": [
        100.0 * np.sum((effects[k] > 0) & valid_mask) / np.sum(valid_mask)
        for k in effect_order
    ],
    "negative_area_percent": [
        100.0 * np.sum((effects[k] < 0) & valid_mask) / np.sum(valid_mask)
        for k in effect_order
    ],
    "q05_effect": [np.nanpercentile(effects[k], 5) for k in effect_order],
    "q25_effect": [np.nanpercentile(effects[k], 25) for k in effect_order],
    "q75_effect": [np.nanpercentile(effects[k], 75) for k in effect_order],
    "q95_effect": [np.nanpercentile(effects[k], 95) for k in effect_order],
})

group_df = pd.DataFrame({
    "group": ["Main effects", "Interaction effects"],
    "components": ["A + B + C", "AB + AC + BC + ABC"],
    "relative_contribution_percent": [main_contrib, interaction_contrib],
})


contrib_csv = os.path.join(result_dir, "standard_effect_absolute_shares.csv")
group_csv = os.path.join(result_dir, "standard_main_interaction_absolute_shares.csv")

save_csv(contrib_df, contrib_csv)
save_csv(group_df, group_csv)

print("\nEffect contribution:")
print(contrib_df)
print("\nMain vs interaction:")
print(group_df)
print(f"Saved: {contrib_csv}")
print(f"Saved: {group_csv}")

# 9.1 Directional contribution analysis
print("\nStep 6.1: Directional contribution analysis")

directional_records = []
total_positive_sum = 0.0
total_negative_sum = 0.0
positive_sums = {}
negative_sums = {}

for k in effect_order:
    arr = effects[k]
    pos_part = np.where(np.isfinite(arr) & (arr > 0), arr, 0.0)
    neg_part = np.where(np.isfinite(arr) & (arr < 0), np.abs(arr), 0.0)
    positive_sums[k] = np.nansum(pos_part)
    negative_sums[k] = np.nansum(neg_part)
    total_positive_sum += positive_sums[k]
    total_negative_sum += negative_sums[k]

for k in effect_order:
    arr = effects[k]
    abs_contribution = contrib[k]
    mean_effect = np.nanmean(arr)

    if total_positive_sum > 0:
        wtd_increasing_contribution = 100.0 * positive_sums[k] / total_positive_sum
    else:
        wtd_increasing_contribution = np.nan

    if total_negative_sum > 0:
        wtd_decreasing_contribution = 100.0 * negative_sums[k] / total_negative_sum
    else:
        wtd_decreasing_contribution = np.nan

    if mean_effect > 0:
        direction_label = "WTD-increasing"
    elif mean_effect < 0:
        direction_label = "WTD-decreasing"
    else:
        direction_label = "Neutral"

    directional_records.append({
        "Component": k,
        "Full name": effect_full_names[k],
        "Definition": effect_interpretation[k],
        "Abs contribution (%)": abs_contribution,
        "Mean effect (m)": mean_effect,
        "Direction by mean": direction_label,
        "WTD-increasing contribution (%)": wtd_increasing_contribution,
        "WTD-decreasing contribution (%)": wtd_decreasing_contribution,
        "Positive magnitude sum": positive_sums[k],
        "Negative magnitude sum": negative_sums[k],
        "Positive area (%)": 100.0 * np.sum((arr > 0) & valid_mask) / np.sum(valid_mask),
        "Negative area (%)": 100.0 * np.sum((arr < 0) & valid_mask) / np.sum(valid_mask),
    })

directional_df = pd.DataFrame(directional_records)

directional_csv = os.path.join(result_dir, "directional_contribution_summary.csv")
directional_xlsx = os.path.join(result_dir, "directional_contribution_summary.xlsx")

directional_df.to_csv(directional_csv, index=False, encoding="utf-8-sig")
try:
    directional_df.to_excel(directional_xlsx, index=False)
except Exception as e:
    print(f"Could not save xlsx file: {e}")

print("\nDirectional contribution summary:")
print(directional_df[[
    "Component", "Abs contribution (%)", "Mean effect (m)",
    "Direction by mean", "WTD-increasing contribution (%)",
    "WTD-decreasing contribution (%)", "Positive area (%)", "Negative area (%)"
]])
print(f"Saved: {directional_csv}")
print(f"Saved: {directional_xlsx}")

# 10. Threshold-filtered dominant effect map
print("\nStep 7: Threshold-filtered dominant effect map")

effect_stack_abs = np.stack([np.abs(effects[k]) for k in effect_order], axis=0)
rank_stack = np.where(np.isfinite(effect_stack_abs), effect_stack_abs, -np.inf)

max_abs = np.max(rank_stack, axis=0)
argmax_idx = np.argmax(rank_stack, axis=0) + 1

sorted_stack = np.sort(rank_stack, axis=0)
second_abs = sorted_stack[-2, :, :]

dominance_ratio = np.full_like(max_abs, np.nan, dtype=np.float32)
valid_ratio_mask = valid_mask & np.isfinite(max_abs) & np.isfinite(second_abs)

m1 = valid_ratio_mask & (second_abs > 0)
dominance_ratio[m1] = max_abs[m1] / second_abs[m1]

m2 = valid_ratio_mask & (second_abs <= 0) & (max_abs > 0)
dominance_ratio[m2] = np.inf

m3 = valid_ratio_mask & (second_abs <= 0) & (max_abs <= 0)
dominance_ratio[m3] = 1.0

if USE_PERCENTILE_THRESHOLD:
    threshold_values = max_abs[valid_mask & np.isfinite(max_abs)]
    abs_threshold = np.nanpercentile(threshold_values, DOMINANT_PERCENTILE)
else:
    abs_threshold = DOMINANT_ABS_THRESHOLD

print(f"Absolute threshold = {abs_threshold:.4f} m")
print(f"Dominance ratio threshold = {DOMINANT_RATIO_THRESHOLD:.2f}")

dominant_idx_raw = np.full_like(max_abs, np.nan, dtype=np.float32)
dominant_idx_raw[valid_mask] = argmax_idx[valid_mask].astype(np.float32)

weak_mask = valid_mask & (max_abs < abs_threshold)
dominant_idx_raw[weak_mask] = 0

mixed_mask = (
    valid_mask
    & (~weak_mask)
    & np.isfinite(dominance_ratio)
    & (dominance_ratio < DOMINANT_RATIO_THRESHOLD)
)
dominant_idx_raw[mixed_mask] = 8
dominant_idx_raw[~valid_mask] = np.nan

if APPLY_MAJORITY_FILTER:
    dominant_idx_filtered = majority_filter_class_map(
        dominant_idx_raw, size=MAJORITY_FILTER_SIZE, preserve_codes=[0, 8]
    )
else:
    dominant_idx_filtered = dominant_idx_raw.copy()

dominant_raw_tif = os.path.join(effect_tif_dir, "dominant_effect_map_threshold_raw.tif")
dominant_filtered_tif = os.path.join(effect_tif_dir, "dominant_effect_map_threshold_filtered.tif")
max_abs_tif = os.path.join(effect_tif_dir, "dominant_max_abs_effect.tif")
dominance_ratio_tif = os.path.join(effect_tif_dir, "dominance_ratio_max_to_second.tif")

save_tif(dominant_idx_raw, dominant_raw_tif)
save_tif(dominant_idx_filtered, dominant_filtered_tif)
save_tif(max_abs, max_abs_tif)
save_tif(dominance_ratio, dominance_ratio_tif)

print(f"Saved: {dominant_filtered_tif}")

# 11. Dominant area statistics
dominant_class_names = {
    0: "Weak effects",
    1: "A: Vegetation restoration",
    2: "B: Agricultural irrigation",
    3: "C: Coal mining",
    4: "AB: Vegetation × Irrigation",
    5: "AC: Vegetation × Mining",
    6: "BC: Irrigation × Mining",
    7: "ABC: Vegetation × Irrigation × Mining",
    8: "Mixed effects",
}


def calculate_area_statistics(class_map, label):
    records = []
    valid_pixels = np.sum(np.isfinite(class_map))

    for code in range(0, 9):
        mask = class_map == code
        pixel_count = int(np.sum(mask))
        area_percent = 100.0 * pixel_count / valid_pixels if valid_pixels > 0 else np.nan
        records.append({
            "map_type": label,
            "effect_scale": "standard_two_level",
            "class_code": code,
            "class_name": dominant_class_names[code],
            "pixel_count": pixel_count,
            "area_percent": area_percent,
        })

    return pd.DataFrame(records)


dominant_area_raw_df = calculate_area_statistics(dominant_idx_raw, "raw_threshold")
dominant_area_filtered_df = calculate_area_statistics(dominant_idx_filtered, "filtered_threshold")

dominant_area_df = pd.concat(
    [dominant_area_raw_df, dominant_area_filtered_df],
    axis=0, ignore_index=True
)

dominant_area_csv = os.path.join(result_dir, "dominant_effect_area_percent_threshold.csv")
save_csv(dominant_area_df, dominant_area_csv)

print("\nDominant area statistics:")
print(dominant_area_df)
print(f"Saved: {dominant_area_csv}")

# 12. Self-contained finite-design diagnostics
from pathlib import Path
ORDER = ('A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC')

CODES = {'S2': (0,0,0), 'S1': (1,0,0), 'S5': (0,1,0),
         'S6': (0,0,1), 'S3': (1,1,0), 'S4': (1,0,1),
         'S7': (0,1,1), 'S8': (1,1,1)}

PAIRS = {'A': [('S1','S2'),('S3','S5'),('S4','S6'),('S8','S7')],
         'B': [('S5','S2'),('S3','S1'),('S7','S6'),('S8','S4')],
         'C': [('S6','S2'),('S4','S1'),('S7','S5'),('S8','S3')]}

def design_diagnostics(scenarios, effects, mask):
    """effects must be standard effects = twice centred regression coefficients."""
    names = list(CODES)
    y = np.stack([scenarios[k] for k in names])
    x = np.array([CODES[k] for k in names])*2-1
    columns = np.array([np.prod(x[:, ['ABC'.index(c) for c in k]], axis=1)
                        for k in ORDER]).T
    beta = np.stack([effects[k]/2 for k in ORDER])
    intercept = np.mean(y, axis=0)
    full = intercept + np.einsum('sk,kij->sij', columns, beta)
    main_only = intercept + np.einsum('sk,kij->sij', columns[:, :3], beta[:3])
    np.testing.assert_allclose(full[:, mask], y[:, mask], atol=1e-9, rtol=1e-10)
    omitted = y-main_only
    rms = np.sqrt(np.mean(omitted**2, axis=0))
    np.testing.assert_allclose(rms[mask]**2, np.sum(beta[3:, mask]**2,axis=0),
                               atol=1e-12, rtol=1e-9)
    # Opposite corners differ only in odd-order centred terms.
    np.testing.assert_allclose((scenarios['S8']-scenarios['S2'])[mask],
        (effects['A']+effects['B']+effects['C']+effects['ABC'])[mask],
        atol=1e-9, rtol=1e-10)
    scenario_variance = np.mean((y-intercept)**2,axis=0)
    relative = np.full_like(rms, np.nan)
    active = mask & (scenario_variance > 0)
    relative[active] = rms[active]/np.sqrt(scenario_variance[active])
    conditional = {k: np.stack([scenarios[a]-scenarios[b] for a,b in pairs])
                   for k,pairs in PAIRS.items()}
    return rms, relative, conditional, omitted

def metric_shares(effects, legacy, mask):
    rows=[]
    for metric, fields, power in [('Legacy differential L1',legacy,1),
                                 ('Standard-effect L1',effects,1),
                                 ('Scenario variance',effects,2)]:
        values=np.array([np.sum(np.abs(fields[k][mask])**power) for k in ORDER])
        total=values.sum()
        shares=100*values/total if total>0 else np.full(7,np.nan)
        for k,v,pct in zip(ORDER,values,shares):
            rows.append(dict(metric=metric,effect=k,aggregate=v,share_percent=pct,
                             interaction_total_percent=float(shares[3:].sum())))
    return pd.DataFrame(rows)

def spatial_ranges(effects, mask, sizes=(5,10,20), n_boot=1000, seed=42):
    """Non-overlapping block resampling: conditional spatial reweighting only.
    Edge blocks kept with their actual valid-cell counts; not population CIs.
    Reports leave-one-block-out sensitivity alongside resampling ranges.
    """
    rng=np.random.default_rng(seed)
    records=[]
    yy,xx=np.indices(mask.shape)
    for size in sizes:
        for offset in (0,size//2):
            keys=np.column_stack(((yy[mask]+offset)//size,(xx[mask]+offset)//size))
            _,labels=np.unique(keys,axis=0,return_inverse=True)
            n=labels.max()+1
            for metric,power in [('Standard-effect L1',1),('Scenario variance',2)]:
                sums=np.array([np.bincount(labels,weights=np.abs(effects[k][mask])**power,
                                           minlength=n) for k in ORDER]).T
                total=sums.sum(axis=0)
                if total.sum()==0: continue
                point=100*total[3:].sum()/total.sum()
                samples=[]
                for _ in range(n_boot):
                    draw=sums[rng.integers(0,n,size=n)].sum(axis=0)
                    if draw.sum()>0: samples.append(100*draw[3:].sum()/draw.sum())
                remaining=total-sums
                den=remaining.sum(axis=1)
                leave=100*remaining[den>0,3:].sum(axis=1)/den[den>0]
                records.append(dict(metric=metric,block_size_cells=size,offset_cells=offset,
                    n_blocks=n,interaction_point_percent=point,
                    spatial_p025=np.percentile(samples,2.5),spatial_p975=np.percentile(samples,97.5),
                    leave_one_block_out_min=float(np.min(leave)) if leave.size else np.nan,
                    leave_one_block_out_max=float(np.max(leave)) if leave.size else np.nan,
                    valid_resamples=len(samples)))
    return pd.DataFrame(records)

CLASS_COLORS = ['#f0f0f0','#8dd3c7','#e2cd36','#8B5A2B','#fb8072',
                '#80b1d3','#fdb462','#b3de69','#bdbdbd']
CLASS_LABELS = ['Weak effects','A: Vegetation restoration','B: Irrigation',
                'C: Coal mining','AB: Vegetation × Irrigation','AC: Vegetation × Mining',
                'BC: Irrigation × Mining','ABC: Three-way interaction','Mixed effects']

def export_three_panel_statistics(scenarios, fields, legacy, mask, raw_map,
                                  filtered_map, out, raster_writer):
    """RMS over eight ANNUAL scenario WTD values at each cell; never over days."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rms, relative, cond, omitted = design_diagnostics(scenarios, fields, mask)
    metric_df = metric_shares(fields, legacy, mask)
    save_csv(metric_df, out/'01_metric_sensitivity.csv')
    raster_writer(rms, str(out/'02_omission_RMS_m.tif'))
    raster_writer(relative, str(out/'02_omission_RMS_over_scenario_SD.tif'))
    threshold_rows=[]; summary_rows=[]
    spreads={}
    def describe(values):
        return dict(mean_m=float(np.mean(values)),median_m=float(np.median(values)),
                    p90_m=float(np.percentile(values,90)),p95_m=float(np.percentile(values,95)),
                    p99_m=float(np.percentile(values,99)),maximum_m=float(np.max(values)))
    summary_rows.append(dict(quantity='Omission RMS',**describe(rms[mask])))
    for tol in DIAGNOSTIC_THRESHOLDS_M:
        threshold_rows.append(dict(quantity='Omission RMS',threshold_m=tol,
            percent_all_common_cells=100*np.mean(rms[mask]>tol)))
    conditional_rows=[]
    for k,arr in cond.items():
        spread=np.max(arr,axis=0)-np.min(arr,axis=0)
        spreads[k]=spread
        raster_writer(spread,str(out/f'03_{k}_background_range_m.tif'))
        summary_rows.append(dict(quantity=f'{k} background range',**describe(spread[mask])))
        for tol in DIAGNOSTIC_THRESHOLDS_M:
            flip=(np.min(arr,axis=0)<-tol)&(np.max(arr,axis=0)>tol)
            threshold_rows.extend([
                dict(quantity=f'{k} background range',threshold_m=tol,
                     percent_all_common_cells=100*np.mean(spread[mask]>tol)),
                dict(quantity=f'{k} opposite signs across backgrounds',threshold_m=tol,
                     percent_all_common_cells=100*np.mean(flip[mask]))])
        for i,(high,low) in enumerate(PAIRS[k]):
            vals=arr[i,mask]
            conditional_rows.append(dict(activity=k,contrast=f'{high}-{low}',
                mean_m=np.mean(vals),mean_absolute_m=np.mean(np.abs(vals)),
                p05_m=np.percentile(vals,5),p95_m=np.percentile(vals,95)))
    save_csv(pd.DataFrame(summary_rows),out/'04_RMS_and_background_range_summary.csv')
    save_csv(pd.DataFrame(threshold_rows),out/'05_threshold_exceedance.csv')
    save_csv(pd.DataFrame(conditional_rows),out/'06_conditional_responses.csv')
    class_rows=[]; overlap_rows=[]
    for tag,classes in [('raw',raw_map),('filtered',filtered_map)]:
        denominator=int(mask.sum()); nonweak=int(np.sum(mask&(classes!=0)))
        for code in range(9):
            use=mask&(classes==code); count=int(use.sum())
            class_rows.append(dict(map_version=tag,class_code=code,class_name=CLASS_LABELS[code],
                cell_count=count,percent_all_common_cells=100*count/denominator,
                percent_nonweak_cells=(100*count/nonweak if code!=0 and nonweak else np.nan)))
            if count:
                row=dict(map_version=tag,class_name=CLASS_LABELS[code],cell_count=count,
                         RMS_mean_m=float(np.mean(rms[use])),RMS_p95_m=float(np.percentile(rms[use],95)))
                for tol in DIAGNOSTIC_THRESHOLDS_M:
                    row[f'RMS_gt_{tol:g}m_percent_within_class']=100*np.mean(rms[use]>tol)
                overlap_rows.append(row)
    save_csv(pd.DataFrame(class_rows),out/'07_dominance_areas_all_and_nonweak.csv')
    save_csv(pd.DataFrame(overlap_rows),out/'08_RMS_by_dominant_class.csv')
    # Compare the omission discrepancy with the spread of annual design responses.
    y=np.stack([scenarios[k] for k in CODES])
    mu=np.mean(y,axis=0)
    total_var=float(np.mean((y[:,mask]-mu[mask])**2))
    omitted_mse=float(np.mean(omitted[:,mask]**2))
    audit=pd.DataFrame([dict(
        complete_scenarios=8,days_per_scenario=365,common_cells=int(mask.sum()),
        pooled_omission_RMS_m=np.sqrt(omitted_mse),
        pooled_scenario_SD_m=np.sqrt(total_var),
        pooled_RMS_to_scenario_SD=(np.sqrt(omitted_mse/total_var) if total_var>0 else np.nan),
        reconstruction_and_orthogonal_identity_checks='passed',
        retained_dominance_tables="raw_and_filtered",
        RMS_colour_levels_m=str(RMS_COLOR_LEVELS),
        RMS_colour_cap_m=RMS_COLOR_LEVELS[-1],
        RMS_colour_scheme="discrete_blue")])
    save_csv(audit,out/'09_calculation_audit.csv')
    # Geographic summaries follow the SAME approximate extent and row order as the maps.
    ny,nx=mask.shape
    lon=lon_min+(np.arange(nx)+.5)*(lon_max-lon_min)/nx
    lat=lat_max-(np.arange(ny)+.5)*(lat_max-lat_min)/ny
    lon_edges=np.linspace(lon_min,lon_max,4);lat_edges=np.linspace(lat_min,lat_max,4)
    zones=[]
    for row in range(3):
        for col in range(3):
            use=mask & ((lat[:,None]>=lat_edges[row])&(lat[:,None]<lat_edges[row+1])) & (
                (lon[None,:]>=lon_edges[col])&(lon[None,:]<lon_edges[col+1]))
            if not use.any():continue
            for version,classes in [('raw',raw_map),('filtered',filtered_map)]:
                zones.append(dict(zone=f'{["South","Central","North"][row]}-{["West","Central","East"][col]}',
                    map_version=version,lon_min=lon_edges[col],lon_max=lon_edges[col+1],
                    lat_min=lat_edges[row],lat_max=lat_edges[row+1],common_cells=int(use.sum()),
                    RMS_mean_m=float(np.mean(rms[use])),RMS_p95_m=float(np.percentile(rms[use],95)),
                    RMS_gt_005m_percent=100*np.mean(rms[use]>.05),
                    single_interaction_dominant_percent=100*np.mean(np.isin(classes[use],[4,5,6,7])),
                    mixed_percent=100*np.mean(classes[use]==8)))
    save_csv(pd.DataFrame(zones),out/'11_geographic_zone_summary.csv')
    return rms,spreads,metric_df


def plot_three_panels(fields, mask, rms, metric_df, boundary, plot_extent, out):
    """Upper left blank; (b) stacked shares, (c) RMS, (d) compact heatmap."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inc=FONT_INCREMENT
    # Use short heatmap labels.
    labels=['Original\nL1','Standard\nL1','Scenario\nvariance']
    matrix=metric_df.pivot(index='effect',columns='metric',values='share_percent').loc[
        list(ORDER),['Legacy differential L1','Standard-effect L1','Scenario variance']]
    abs_sum=np.array([np.sum(np.abs(fields[k][mask])) for k in ORDER])
    if abs_sum.sum()<=0:raise ValueError('All effects are zero: percentage shares undefined.')
    shares=100*abs_sum/abs_sum.sum()
    np.testing.assert_allclose(shares,matrix.values[:,1],rtol=1e-12,atol=1e-12)
    with plt.rc_context({'font.family':['Arial','DejaVu Sans'],'font.size':11+inc,
                         'axes.titlesize':13+inc,'axes.labelsize':12+inc,
                         'xtick.labelsize':10+inc,'ytick.labelsize':11+inc}):
        fig=plt.figure(figsize=(14,10.5),layout='constrained')
        gs=fig.add_gridspec(2,2,width_ratios=[1.05,1.0],height_ratios=[1,1],
                            hspace=.12,wspace=.10)
        # Leave the upper-left panel blank.
        blank=fig.add_subplot(gs[0,0]);blank.set_axis_off()
        ax_b=fig.add_subplot(gs[0,1])
        ax_c=fig.add_subplot(gs[1,0])
        ax_d=fig.add_subplot(gs[1,1])
        positions=[.35,1.35];width=.48
        for pos,indices in zip(positions,([0,1,2],[3,4,5,6])):
            bottom=0.
            for i in indices:
                value=shares[i]
                ax_b.bar(pos,value,bottom=bottom,width=width,
                         color=CLASS_COLORS[i+1],edgecolor='black',linewidth=.65)
                if value>=3.5:
                    ax_b.text(pos,bottom+value/2,f'{ORDER[i]}\n{value:.1f}%',
                              ha='center',va='center',fontsize=10+inc)
                elif value>0:
                    ax_b.annotate(f'{ORDER[i]} {value:.1f}%',xy=(pos+width/2,bottom+value/2),
                        xytext=(pos+width/2+.10,bottom+value/2),ha='left',va='center',fontsize=9+inc,
                        arrowprops={'arrowstyle':'-','lw':.65,'color':'black'})
                bottom+=value
            ax_b.text(pos,bottom+1.2,f'{bottom:.1f}%',ha='center',va='bottom',
                      fontweight='bold',fontsize=11+inc)
        ceiling=max(75,float(np.ceil((max(shares[:3].sum(),shares[3:].sum())+8)/10)*10))
        ax_b.set_ylim(0,ceiling);ax_b.set_yticks(np.arange(0,ceiling+1,15))
        ax_b.set_xlim(-.28,2.20)
        ax_b.set_xticks(positions,['Main\neffects','Interaction\neffects'])
        ax_b.set_ylabel('Absolute-effect share (%)')
        # Panel (c): discrete blue color scale.
        # Display intervals only, not significance thresholds.
        print("Panel (c): discrete blue RMS color scale.")
        rms_levels = np.asarray(RMS_COLOR_LEVELS, dtype=float)
        rms_cmap = ListedColormap(RMS_MAP_COLORS, name="rms_discrete_blue")
        rms_cmap.set_over(RMS_OVER_COLOR)
        rms_cmap.set_bad("white")
        rms_norm = BoundaryNorm(rms_levels, ncolors=rms_cmap.N, clip=False)
        rms_array = np.asarray(rms, dtype=float)
        plot_mask = np.asarray(mask, dtype=bool) & np.isfinite(rms_array)
        if not np.any(plot_mask):
            raise ValueError("No finite valid RMS cells available for panel (c).")
        rms_plot = np.ma.masked_where(~plot_mask, rms_array)
        im = ax_c.imshow(
            rms_plot, origin="upper", extent=plot_extent,
            cmap=rms_cmap, norm=rms_norm, interpolation="nearest",
        )
        ax_c.set_facecolor("white")
        if boundary is not None:
            boundary.boundary.plot(ax=ax_c, color="#333333", linewidth=.8)
        set_degree_ticks(ax_c)
        ax_c.set_anchor('N')
        # BoundaryNorm maps values equal to the last boundary to the over colour.
        has_over = bool(np.any(rms_array[plot_mask] >= rms_levels[-1]))
        cb = fig.colorbar(
            im, ax=ax_c, pad=.025, shrink=.92,
            boundaries=rms_levels, ticks=rms_levels, spacing="uniform",
            extend="max" if has_over else "neither",
        )
        cb.set_ticklabels(["0", "0.01", "0.025", "0.05", "0.10", "0.20"])
        cb.set_label('Eight-scenario RMS discrepancy (m)', fontsize=11+inc)
        cb.ax.tick_params(labelsize=10+inc)
        hm=ax_d.imshow(matrix.values,cmap='YlOrRd',vmin=0,
                       vmax=max(50,float(matrix.values.max())),aspect='auto')
        ax_d.set_xticks(range(3),labels,fontsize=9.5+inc)
        ax_d.set_yticks(range(7),ORDER)
        for i in range(7):
            for j in range(3):
                value=matrix.values[i,j]
                ax_d.text(j,i,f'{value:.1f}',ha='center',va='center',fontsize=12+inc,
                          color='white' if value>=30 else 'black')
        heat_cb=fig.colorbar(hm,ax=ax_d,pad=.025,shrink=.92)
        heat_cb.set_label('Share (%)',fontsize=12+inc)
        heat_cb.ax.tick_params(labelsize=10+inc)
        # Show panel letters only.
        for ax,label in [(ax_b,'(b)'),(ax_c,'(c)'),(ax_d,'(d)')]:
            ax.text(0,1.03,label,transform=ax.transAxes,ha='left',va='bottom',
                    fontsize=13+inc,fontweight='bold',clip_on=False)
        for ext in ('png','pdf'):
            figure_path = out/f'Figure_442_bcd_layout_blue.{ext}'
            fig.savefig(figure_path, dpi=FIGURE_DPI)
            print(f'Figure saved: {figure_path.resolve()}')
        plt.close(fig)
    save_csv(pd.DataFrame({'effect':list(ORDER),'standard_L1_share_percent':shares}),
             out/'Figure_442_panel_b_values.csv')
    save_csv(matrix.reset_index(),out/'Figure_442_panel_d_values.csv')


# 13. Three-panel figure and diagnostics
diagnostic_dir=os.path.join(result_dir,'three_panel_diagnostics')
rms_map,background_ranges,metrics_df=export_three_panel_statistics(
    scenario_data,effects,legacy_effects,valid_mask,dominant_idx_raw,dominant_idx_filtered,
    diagnostic_dir,save_tif)
plot_three_panels(effects,valid_mask,rms_map,metrics_df,boundary_wgs,extent,fig_dir)
if DO_SPATIAL_SENSITIVITY:
    spatial_df=spatial_ranges(effects,valid_mask,sizes=BLOCK_SIZES,
                              n_boot=N_BOOTSTRAP,seed=BOOTSTRAP_RANDOM_SEED)
    save_csv(spatial_df,os.path.join(diagnostic_dir,'10_spatial_reweighting_ranges.csv'))
print('\nCompleted: ./11_RC_442_bcd_layout/')
print('Panels: (b) standard L1 shares; (c) omission RMS; (d) metric sensitivity.')
print('Panel (b) uses the Standard L1 column of panel (d).')


# 14. Groundwater-response classification (Table S6)
# Use current-run D, R, and dominant-effect arrays.
RESPONSE_CLASS_NAMES = {
    0: "Unclassified / transition zone",
    1: "Compound amplified drawdown zone",
    2: "Mining-dominated drawdown zone",
    3: "Compensated interaction response zone",
    4: "Limited-drawdown response zone",
}

def response_mode(values):
    values = values[np.isfinite(values)].astype(int)
    if values.size == 0:
        return np.nan
    nonzero = values[values > 0]
    if nonzero.size:
        values = nonzero
    return np.argmax(np.bincount(values))

def response_modal_filter(arr, valid, size=3):
    out = generic_filter(arr, response_mode, size=size, mode="nearest")
    out[~valid] = np.nan
    return out

def response_reassign_patches(arr, valid, min_pixels=9):
    # Compute one modal map per pass.
    out = arr.copy()
    local = response_modal_filter(out, valid, RESPONSE_MODE_SIZE)
    structure = np.ones((3, 3), dtype=bool)
    for cls in (1, 2, 3, 4):
        labels, n = ndimage.label(out == cls, structure=structure)
        if n:
            sizes = np.bincount(labels.ravel())
            for pid in range(1, n + 1):
                if sizes[pid] < min_pixels:
                    patch = labels == pid
                    out[patch] = local[patch]
    out[~valid] = np.nan
    return out

def response_postprocess(raw, valid):
    out = response_modal_filter(raw, valid, RESPONSE_MODE_SIZE)
    out = response_reassign_patches(out, valid, RESPONSE_MIN_PATCH_PIXELS)
    structure = np.ones((3, 3), dtype=bool)
    closed = np.full(raw.shape, np.nan)
    closed[valid] = 0
    for cls in (4, 3, 2, 1):
        mask = (out == cls) & valid
        if RESPONSE_CLOSING_ITER > 0:
            mask = ndimage.binary_closing(mask, structure=structure,
                                          iterations=RESPONSE_CLOSING_ITER)
        closed[mask & valid] = cls
    out = closed
    if RESPONSE_EXPAND_ITER > 0:
        expand1 = ndimage.binary_dilation((out == 1) & valid, structure=structure,
                                          iterations=RESPONSE_EXPAND_ITER) & valid
        expand2 = ndimage.binary_dilation((out == 2) & valid, structure=structure,
                                          iterations=RESPONSE_EXPAND_ITER) & valid
        out[expand2] = 2
        out[expand1] = 1
    out = response_reassign_patches(out, valid, RESPONSE_MIN_PATCH_PIXELS)
    out[~valid] = np.nan
    return out

def response_initial_classes(D, R, dominant, mining_significant, valid):
    raw = np.full(D.shape, np.nan)
    raw[valid] = 0
    mining_related = np.isin(dominant, [3, 5, 6, 7])
    mining_indicator = mining_related | mining_significant
    middle = np.abs(R) <= RESPONSE_R_THRESHOLD
    conditions = {
        4: valid & (D <= RESPONSE_D_THRESHOLD) & middle & ~mining_significant,
        3: valid & (R < -RESPONSE_R_THRESHOLD) & (D <= RESPONSE_COMPENSATED_D_MAX),
        2: valid & (D > RESPONSE_D_THRESHOLD) & middle & mining_indicator,
        1: valid & (D > RESPONSE_D_THRESHOLD) & (R > RESPONSE_R_THRESHOLD) & mining_indicator,
    }
    if np.any(np.sum(np.stack(list(conditions.values())), axis=0) > 1):
        raise RuntimeError("Initial response-class criteria overlap.")
    for cls in (4, 3, 2, 1):
        raw[conditions[cls]] = cls
    return raw

def read_response_gistar(path, shape):
    from rasterio.warp import reproject
    from rasterio.crs import CRS
    if not os.path.isfile(path):
        raise FileNotFoundError("Mining Gi* input missing: " + path +
                                "\nSet MINING_GISTAR_TIF in section 0.3.")
    target_transform = make_transform(np.empty(shape))
    target_crs = CRS.from_epsg(4326)
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError("Gi* input CRS is missing. Verify it before use.")
        data = src.read(1, masked=True).astype(float).filled(np.nan)
        same = (src.shape == shape and src.crs == target_crs and
                np.allclose(tuple(src.transform), tuple(target_transform),
                            rtol=0, atol=1e-8))
        if same:
            out = data
        elif ALLOW_GISTAR_NEAREST_REPROJECT:
            print("Explicit nearest-neighbour alignment of Gi* raster.")
            out = np.full(shape, np.nan)
            reproject(source=data, destination=out,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=target_transform, dst_crs=target_crs,
                      src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.nearest)
        else:
            raise ValueError("Mining Gi* grid differs from the current WTD grid. "
                             "Check CRS, extent, cell size and grid orientation. "
                             "Enable ALLOW_GISTAR_NEAREST_REPROJECT only after verification.")
    out[~np.isfinite(out)] = np.nan
    return out

def mining_significance_from_codes(codes, mask, encoding):
    vals = codes[mask & np.isfinite(codes)]
    print("\nGi* raster diagnostic")

    print("Gi* minimum:", np.nanmin(vals))
    print("Gi* maximum:", np.nanmax(vals))
    print("Gi* unique values:", np.unique(vals)[:30])
    print("Gi* percentiles:",
          np.nanpercentile(vals, [0, 25, 50, 75, 100]))
    if vals.size == 0:
        raise ValueError("No valid Gi* values in the common WTD domain.")
    if encoding == "confidence":
        if np.any(np.abs(vals) > 100) or (0 < np.max(np.abs(vals)) <= 1):
            raise ValueError("Gi* values do not appear to be confidence codes. "
                             "Verify MINING_GISTAR_ENCODING and the source raster.")
        return np.isfinite(codes) & (codes >= 90), "positive confidence code >= 90"
    if encoding == "hotspot_pvalue":
        if np.any((vals < 0) | (vals > 1)):
            raise ValueError("Hotspot p-values must be in [0, 1].")
        return np.isfinite(codes) & (codes <= 0.10), "hotspot-specific p-value <= 0.10"
    raise ValueError("Unknown MINING_GISTAR_ENCODING: " + str(encoding))

def build_current_response_outputs(D, R, dominant, common, gistar, output_dir):
    import json
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (D.shape == R.shape == dominant.shape == common.shape == gistar.shape):
        raise ValueError("Response input shapes differ.")
    significance, rule = mining_significance_from_codes(gistar, common, MINING_GISTAR_ENCODING)
    valid = (common & np.isfinite(D) & np.isfinite(R) & np.isfinite(dominant)
             & np.isfinite(gistar) & np.isin(dominant, np.arange(1,9)))
    if not valid.any():
        raise ValueError("No valid non-weak cells remain for response classification.")
    raw = response_initial_classes(D, R, dominant, significance, valid)
    final = response_postprocess(raw, valid)
    if not np.array_equal(np.isfinite(final), valid) or not np.all(np.isin(final[valid], range(5))):
        raise RuntimeError("Invalid final response map or domain.")
    # Keep legacy filenames; classes represent response screening, not ecological risk.
    def write_codes(arr, path):
        payload = np.where(np.isfinite(arr), arr, -9999).astype(np.int16)
        with rasterio.open(path, "w", driver="GTiff", height=D.shape[0], width=D.shape[1],
                           count=1, dtype="int16", crs="EPSG:4326",
                           transform=make_transform(D), nodata=-9999, compress="lzw") as dst:
            dst.write(payload, 1)
    write_codes(raw, out/"groundwater_risk_classification_raw.tif")
    write_codes(final, out/"groundwater_risk_classification_smooth_expand.tif")
    write_codes(np.where(common & np.isfinite(gistar), significance.astype(float), np.nan),
                out/"mining_significance_indicator.tif")
    write_codes(np.where(common, valid.astype(float), np.nan), out/"response_valid_domain.tif")
    # Export current-run input snapshots.
    for name, arr in {"delta_WTD_combined": D, "delta_WTD_nonlin": R,
                      "dominant_effect_map_threshold_filtered": dominant,
                      "mining_GiStar_aligned": gistar}.items():
        save_tif(np.where(common, arr, np.nan), out/(name+".tif"))
    counts = []
    for stage, arr in [("initial", raw), ("final", final)]:
        for cls, name in RESPONSE_CLASS_NAMES.items():
            use = valid & (arr == cls)
            n = int(use.sum())
            counts.append({"stage":stage, "class_code":cls, "class_name":name,
                           "pixel_count":n, "valid_grid_cells":int(valid.sum()),
                           "percent_valid_grid_cells":100*n/valid.sum(),
                           "median_combined_delta_WTD_m":float(np.median(D[use])) if n else np.nan,
                           "median_nonlinear_residual_m":float(np.median(R[use])) if n else np.nan})
    table = pd.DataFrame(counts)
    save_csv(table, out/"response_class_statistics_initial_final.csv")
    save_csv(table.loc[table.stage=="final"], out/"groundwater_risk_area_statistics_smooth_expand.csv")
    transitions = pd.crosstab(pd.Series(raw[valid].astype(int),name="initial_class"),
                              pd.Series(final[valid].astype(int),name="final_class"))
    transitions = transitions.reindex(index=range(5),columns=range(5),fill_value=0)
    save_csv(transitions.reset_index(), out/"response_class_transition_counts.csv")
    audit = {
        "effect_scale":"standard_two_level", "reference_scenario":"S2",
        "D":"S8-S2", "R":"(S8-S2)-[(S1-S2)+(S5-S2)+(S6-S2)]",
        "dominant_map":"same-run, standard two-level effects after modal filtering",
        "common_domain":"inside MUUS, all eight WTD scenarios valid for all 365 days",
        "mining_gistar_source":os.path.abspath(MINING_GISTAR_TIF),
        "mining_encoding":MINING_GISTAR_ENCODING, "mining_rule":rule,
        "allow_gistar_nearest_reproject":ALLOW_GISTAR_NEAREST_REPROJECT,
        "WTD_deepening_threshold_m":RESPONSE_D_THRESHOLD,
        "nonlinear_threshold_m":RESPONSE_R_THRESHOLD,
        "compensated_D_upper_limit_m":RESPONSE_COMPENSATED_D_MAX,
        "modal_size":RESPONSE_MODE_SIZE, "small_patch_threshold_cells":RESPONSE_MIN_PATCH_PIXELS,
        "closing_iterations":RESPONSE_CLOSING_ITER, "dilation_iterations":RESPONSE_EXPAND_ITER,
        "common_cells":int(common.sum()),
        "common_cells_missing_gistar":int((common & ~np.isfinite(gistar)).sum()),
        "weak_cells_common":int((common & (dominant==0)).sum()),
        "classification_valid_cells":int(valid.sum()),
        "classification_mixed_cells":int((valid & (dominant==8)).sum()),
        "changed_by_spatial_generalisation":int((valid & (raw!=final)).sum()),
    }
    (out/"response_classification_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print("Mining rule:", rule)
    print("Response classification: common =", int(common.sum()), "valid =", int(valid.sum()))
    print(table.loc[table.stage=="final", ["class_code","pixel_count","percent_valid_grid_cells"]])
    print("Saved response maps/tables:", out)
    return raw, final, valid

if RUN_RESPONSE_CLASSIFICATION:
    response_output_dir = os.path.join(result_dir,"groundwater_response_classification")
    gistar_current = read_response_gistar(MINING_GISTAR_TIF, common_mask.shape)
    response_raw, response_final, response_valid = build_current_response_outputs(
        combined_response_S8_minus_S2, baseline_nonlinear_residual, dominant_idx_filtered,
        common_mask, gistar_current, response_output_dir)


# 15. Figure 16 using current-run inputs
def plot_current_response_figure(current_response_dir, current_boundary_path, current_irrigation_file,
                                 current_D, current_R, current_baseline, current_final):
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
    from matplotlib.patches import Patch

    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import xy, from_bounds
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    import geopandas as gpd
    from pyproj import Transformer
    from scipy.spatial import cKDTree


    # 0. Plot settings
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.usetex"] = False
    plt.rcParams["mathtext.fontset"] = "stixsans"


    FONT_PANEL = 16 - 1
    FONT_TITLE = 15 - 1
    FONT_AXIS_LABEL = 14 - 1
    FONT_TICK = 14 - 1
    FONT_LEGEND = 15 - 1
    FONT_TEXT = 13 - 1


    # 1. Input and output paths
    # Use current-run classification and WTD.
    boundary_shp = current_boundary_path
    risk_input_dir = current_response_dir
    risk_smooth_tif = os.path.join(current_response_dir,"groundwater_risk_classification_smooth_expand.tif")
    risk_stats_csv = None
    baseline_wtd_tif = None
    vegetation_restoration_file = RESPONSE_VEGETATION_FILE
    irrigation_file = current_irrigation_file
    DRIVER_GRID_FLIP_Y = RESPONSE_DRIVER_FLIP_Y
    mining_sites_file = RESPONSE_MINING_SITES_FILE
    MINING_LON_COLUMN = "lon"
    MINING_LAT_COLUMN = "lat"
    MINING_DISTANCE_CRS = "EPSG:32649"
    fig15_output_dir = os.path.join(current_response_dir,"Figure16")
    os.makedirs(fig15_output_dir, exist_ok=True)
    mining_distance_km_tif = os.path.join(fig15_output_dir,"distance_to_nearest_mine_km.tif")
    output_png = os.path.join(fig15_output_dir,"Figure16_groundwater_response_integrated.png")
    output_pdf = os.path.join(fig15_output_dir,"Figure16_groundwater_response_integrated.pdf")

    # 2. Analysis settings
    NONLINEAR_THRESHOLD = RESPONSE_R_THRESHOLD

    SHALLOW_WTD_THRESHOLD_M = 5.0
    VEGETATION_RESTORATION_THRESHOLD = 0.0
    IRRIGATION_THRESHOLD = 0.0
    NEAR_MINING_DISTANCE_KM = 2.0

    CONTEXT_LABELS = [
        "Shallow baseline\nWTD (<5 m)",
        "High-intensity\nrestoration\narea",
        "Irrigated\narea",
        "Near-mining\narea (≤ 2 km)",
    ]

    RESTORATION_B3_LOWER_THRESHOLD = RESPONSE_B3_LOWER_THRESHOLD
    RESTORATION_B3_PERCENTILE = RESPONSE_B3_PERCENTILE

    BUBBLE_MIN_SIZE = 45.0
    BUBBLE_SIZE_SCALE = 14.0

    RISK_ORDER = [1, 2, 3, 4, 0]
    RISK_NAMES = {
        0: "Unclassified / transition zone",
        1: "Compound amplified drawdown zone",
        2: "Mining-dominated drawdown zone",
        3: "Compensated interaction response zone",
        4: "Limited-drawdown response zone",
    }
    RISK_SHORT_LABELS = {
        1: "Compound amplified",
        2: "Mining-dominated",
        3: "Compensated interaction",
        4: "Limited drawdown",
        0: "Unclassified / transition",
    }

    risk_colors = [
        "#F2F2F2",
        "#F3A6B3",
        "#F6C38B",
        "#8FBCE6",
        "#C7B6E5",
    ]

    risk_cmap = ListedColormap(risk_colors)
    risk_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], risk_cmap.N)

    risk_legend_elements = [
        Patch(facecolor=risk_colors[1], edgecolor="black", linewidth=0.4,
              label="Compound amplified drawdown zone"),
        Patch(facecolor=risk_colors[2], edgecolor="black", linewidth=0.4,
              label="Mining-dominated drawdown zone"),
        Patch(facecolor=risk_colors[3], edgecolor="black", linewidth=0.4,
              label="Compensated interaction response zone"),
        Patch(facecolor=risk_colors[4], edgecolor="black", linewidth=0.4,
              label="Limited-drawdown response zone"),
        Patch(facecolor=risk_colors[0], edgecolor="black", linewidth=0.4,
              label="Unclassified / transition zone"),
    ]


    # 3. Basic helper functions
    def require_file(path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cannot find input file:\n{path}")


    def read_reference_raster(path):
        require_file(path)
        with rasterio.open(path) as src:
            arr = src.read(1).astype(float)
            profile = src.profile.copy()
            bounds = src.bounds
            nodata = src.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan
        return arr, profile, bounds


    def read_raster_to_reference(path, ref_profile, categorical=False):
        require_file(path)
        with rasterio.open(path) as src:
            src_arr = src.read(1).astype(float)
            if src.nodata is not None:
                src_arr[src_arr == src.nodata] = np.nan

            same_grid = (
                src.height == ref_profile["height"]
                and src.width == ref_profile["width"]
                and src.transform == ref_profile["transform"]
                and src.crs == ref_profile.get("crs")
            )
            if same_grid:
                out = src_arr
            else:
                out = np.full(
                    (ref_profile["height"], ref_profile["width"]), np.nan, dtype=float
                )
                reproject(
                    source=src_arr, destination=out,
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=ref_profile["transform"], dst_crs=ref_profile.get("crs"),
                    src_nodata=np.nan, dst_nodata=np.nan,
                    resampling=Resampling.nearest if categorical else Resampling.bilinear,
                )
        out[~np.isfinite(out)] = np.nan
        return out


    def read_csv_with_common_encodings(path, header=None):
        errors = []
        for encoding in ["utf-8-sig", "gb18030", "gbk"]:
            try:
                return pd.read_csv(path, header=header, encoding=encoding)
            except UnicodeDecodeError as exc:
                errors.append(f"{encoding}: {exc}")
        raise UnicodeError(f"Cannot decode CSV: {path}\n" + "\n".join(errors))


    def read_driver_grid_to_reference(path, ref_profile):
        require_file(path)
        ext = os.path.splitext(path)[1].lower()

        if ext == ".csv":
            arr = read_csv_with_common_encodings(path, header=None).values.astype(float)
        elif ext == ".npy":
            arr = np.load(path).astype(float)
            if arr.ndim > 2:
                arr = np.nanmean(arr, axis=tuple(range(arr.ndim - 2)))
        elif ext in [".tif", ".tiff"]:
            return read_raster_to_reference(path, ref_profile, categorical=False)
        else:
            raise ValueError(f"Unsupported driver-grid format: {ext}. Use CSV, NPY, or GeoTIFF.")

        arr[(~np.isfinite(arr)) | (arr == -9999.0)] = np.nan
        if DRIVER_GRID_FLIP_Y:
            arr = np.flipud(arr)

        expected_shape = (ref_profile["height"], ref_profile["width"])
        if arr.shape != expected_shape:
            raise ValueError(
                f"Driver grid shape does not match risk raster:\n"
                f"file={path}\nshape={arr.shape}, expected={expected_shape}"
            )
        return arr


    def save_float_raster(path, arr, ref_profile):
        profile = ref_profile.copy()
        profile.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")
        out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(out, 1)


    def read_boundary_wgs(path):
        require_file(path)
        boundary = gpd.read_file(path)
        if boundary.crs is None:
            boundary = boundary.set_crs("EPSG:4326")
        return boundary.to_crs("EPSG:4326")


    def build_inside_mask(shape, ref_profile, gdf):
        ny, nx = shape
        if gdf is None:
            return np.ones(shape, dtype=bool)

        ref_crs = ref_profile.get("crs")
        gdf_wgs = gdf.copy()
        if ref_crs is not None and gdf_wgs.crs is not None and gdf_wgs.crs != ref_crs:
            gdf_wgs = gdf_wgs.to_crs(ref_crs)

        inside = rasterize(
            [(geom, 1) for geom in gdf_wgs.geometry],
            out_shape=shape,
            transform=ref_profile["transform"],
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        ).astype(bool)
        return inside


    def draw_panel_label(ax, label, x=0.015, y=0.98, fontsize=FONT_PANEL):
        ax.text(x, y, label, transform=ax.transAxes,
                ha="left", va="top", fontsize=fontsize, fontweight="bold")


    def set_risk_map_ticks(ax, risk_bounds, risk_crs, fontsize=10):
        if risk_crs is not None and risk_crs.is_geographic:
            x_min, x_max = risk_bounds.left, risk_bounds.right
            y_min, y_max = risk_bounds.bottom, risk_bounds.top
            xticks = np.arange(np.ceil(x_min), np.floor(x_max) + 1, 1)
            yticks = np.arange(np.ceil(y_min), np.floor(y_max) + 1, 1)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_xticklabels([f"{int(x)}°E" for x in xticks], fontsize=fontsize)
            ax.set_yticklabels([f"{int(y)}°N" for y in yticks], fontsize=fontsize)
        else:
            ax.tick_params(labelsize=fontsize)


    # 4. Inset pie / area chart
    def draw_inset_pie(
            parent_ax, values, labels, colors,
            inset_bounds=(0.69, 0.05, 0.26, 0.26),
            startangle=90, inner_label_threshold=6.0,
            fontsize=9, edgecolor="white"
    ):
        pie_ax = parent_ax.inset_axes(inset_bounds)
        pie_ax.set_facecolor("white")
        for spine in pie_ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_edgecolor("black")
        pie_ax.patch.set_alpha(1.0)
        pie_ax.set_aspect("equal")

        values = np.asarray(values, dtype=float)
        labels = np.asarray(labels)
        valid = np.isfinite(values) & (values > 0)
        values = values[valid]
        labels = labels[valid]
        colors = np.asarray(colors, dtype=object)[valid]

        wedges, _ = pie_ax.pie(
            values, colors=colors, startangle=startangle,
            counterclock=False, radius=1.03, labels=None,
            wedgeprops=dict(edgecolor=edgecolor, linewidth=0.7)
        )
        total = np.nansum(values)

        # Collect small slices for external labels.
        external = []
        for wedge, val, lab in zip(wedges, values, labels):
            pct = 100.0 * val / total if total > 0 else np.nan
            theta = 0.5 * (wedge.theta1 + wedge.theta2)
            theta_rad = np.deg2rad(theta)

            if pct >= inner_label_threshold:
                r = 0.68
                pie_ax.text(
                    r * np.cos(theta_rad), r * np.sin(theta_rad),
                    f"{pct:.1f}%", ha="center", va="center",
                    fontsize=fontsize, color="black"
                )
            elif pct >= 3.0:
                external.append((theta_rad, pct))

        # Align external labels on the right without overlap.
        if external:
            external.sort(key=lambda x: np.sin(x[0]))
            n = len(external)
            y_positions = np.linspace(0.75, -0.75, n) if n > 1 else [0.0]

            for (theta_rad, pct), y_text in zip(external, y_positions):
                x0 = 0.92 * np.cos(theta_rad)
                y0 = 0.92 * np.sin(theta_rad)
                x1 = 1.35
                pie_ax.annotate(
                    f"{pct:.1f}%",
                    xy=(x0, y0), xytext=(x1, y_text),
                    ha="left", va="center",
                    fontsize=fontsize - 2,
                    arrowprops=dict(
                        arrowstyle="-", lw=0.55, color="0.25",
                        shrinkA=0, shrinkB=0,
                        connectionstyle="arc3,rad=0.0"
                    )
                )

        pie_ax.set_xticks([])
        pie_ax.set_yticks([])
        pie_ax.set_title("")
        pie_ax.set_xlim(-1.15, 1.55)
        pie_ax.set_ylim(-1.15, 1.15)
        return pie_ax


    def get_risk_area_values(risk_map, stats_csv=None):
        if stats_csv is not None and os.path.exists(stats_csv):
            stats_df = pd.read_csv(stats_csv)
            values = []
            for cls in RISK_ORDER:
                row = stats_df.loc[stats_df["class_code"] == cls]
                values.append(float(row["percent_valid_area"].iloc[0]) if not row.empty else 0.0)
            return values

        valid = np.isfinite(risk_map)
        total = np.sum(valid)
        return [
            100.0 * np.sum(risk_map == cls) / total if total else np.nan
            for cls in RISK_ORDER
        ]


    def add_risk_area_pie(ax, risk_map):
        values = get_risk_area_values(risk_map, None)
        labels = ["Amplified", "Mining", "Comp.", "Limited", "Trans."]
        colors = [risk_colors[cls] for cls in RISK_ORDER]
        return draw_inset_pie(
            parent_ax=ax, values=values, labels=labels, colors=colors,
            inset_bounds=(0.67, 0.02, 0.28, 0.28),
            startangle=90, inner_label_threshold=6.0, fontsize=13
        )


    # 5. Mining-distance raster
    def read_mining_sites(path):
        require_file(path)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".csv":
            df = None
            encoding_errors = []
            for encoding in ["utf-8-sig", "gb18030", "gbk"]:
                try:
                    df = pd.read_csv(path, encoding=encoding)
                    print(f"Mining-site CSV encoding: {encoding}")
                    break
                except UnicodeDecodeError as exc:
                    encoding_errors.append(f"{encoding}: {exc}")
            if df is None:
                raise UnicodeError(
                    "Cannot decode mining-site CSV with utf-8-sig, gb18030, or gbk.\n"
                    + "\n".join(encoding_errors)
                )
            df.columns = df.columns.astype(str).str.strip()
            missing = {MINING_LON_COLUMN, MINING_LAT_COLUMN} - set(df.columns)
            if missing:
                raise ValueError(f"Missing mine-coordinate columns in CSV: {sorted(missing)}")
            df[MINING_LON_COLUMN] = pd.to_numeric(df[MINING_LON_COLUMN], errors="coerce")
            df[MINING_LAT_COLUMN] = pd.to_numeric(df[MINING_LAT_COLUMN], errors="coerce")
            df = df.dropna(subset=[MINING_LON_COLUMN, MINING_LAT_COLUMN]).copy()
            if df.empty:
                raise ValueError("No valid numeric lon/lat records were found in the mining CSV.")
            print(f"Valid mining-site coordinates: {len(df)}")
            return gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df[MINING_LON_COLUMN], df[MINING_LAT_COLUMN]),
                crs="EPSG:4326"
            )
        mines = gpd.read_file(path)
        if mines.crs is None:
            mines = mines.set_crs("EPSG:4326")
        return mines


    def build_distance_to_nearest_mine(ref_profile, mine_file, out_tif):
        mines = read_mining_sites(mine_file).to_crs(MINING_DISTANCE_CRS)
        mines = mines.loc[~mines.geometry.is_empty & mines.geometry.notna()].copy()
        if mines.empty:
            raise ValueError("No valid mining geometries were found.")
        mine_points = mines.geometry.centroid
        mine_xy = np.column_stack([mine_points.x.values, mine_points.y.values])
        tree = cKDTree(mine_xy)

        height, width = ref_profile["height"], ref_profile["width"]
        rows, cols = np.indices((height, width))
        x_grid, y_grid = xy(ref_profile["transform"], rows, cols, offset="center")
        x_grid = np.asarray(x_grid, dtype=float)
        y_grid = np.asarray(y_grid, dtype=float)

        ref_crs = ref_profile.get("crs")
        if ref_crs is None:
            raise ValueError("Risk raster has no CRS; mining distance cannot be calculated.")
        transformer = Transformer.from_crs(ref_crs, MINING_DISTANCE_CRS, always_xy=True)
        x_m, y_m = transformer.transform(x_grid.ravel(), y_grid.ravel())
        query_xy = np.column_stack([x_m, y_m])
        distance_m, _ = tree.query(query_xy, k=1)
        distance_km = distance_m.reshape(height, width) / 1000.0
        save_float_raster(out_tif, distance_km, ref_profile)
        return distance_km


    def get_mining_distance(ref_profile):
        if RESPONSE_DISTANCE_SOURCE_TIF is not None:
            print("Using verified distance raster:", RESPONSE_DISTANCE_SOURCE_TIF)
            return read_raster_to_reference(RESPONSE_DISTANCE_SOURCE_TIF, ref_profile, categorical=False)
        return build_distance_to_nearest_mine(
            ref_profile, mining_sites_file, mining_distance_km_tif
        )


    # 6. Statistics
    def class_distribution_statistics(risk_map, combined, nonlinear):
        records = []
        for cls in RISK_ORDER:
            mask = (
                (risk_map == cls)
                & np.isfinite(combined)
                & np.isfinite(nonlinear)
            )
            cvals = combined[mask]
            nvals = nonlinear[mask]
            records.append({
                "class_code": cls,
                "class_name": RISK_NAMES[cls],
                "n_pixels": int(mask.sum()),
                "combined_q25_m": np.nanpercentile(cvals, 25) if cvals.size else np.nan,
                "combined_median_m": np.nanmedian(cvals) if cvals.size else np.nan,
                "combined_q75_m": np.nanpercentile(cvals, 75) if cvals.size else np.nan,
                "nonlinear_q25_m": np.nanpercentile(nvals, 25) if nvals.size else np.nan,
                "nonlinear_median_m": np.nanmedian(nvals) if nvals.size else np.nan,
                "nonlinear_q75_m": np.nanpercentile(nvals, 75) if nvals.size else np.nan,
            })
        return pd.DataFrame(records)


    def risk_context_statistics(
        risk_map, combined_delta_wtd, baseline_wtd,
        vegetation_restoration, irrigation, mining_distance_km
    ):
        positive_restoration = (
            np.isfinite(vegetation_restoration)
            & (vegetation_restoration > VEGETATION_RESTORATION_THRESHOLD)
        )
        if RESTORATION_B3_LOWER_THRESHOLD is None:
            positive_values = vegetation_restoration[positive_restoration]
            if positive_values.size == 0:
                raise ValueError("No positive Delta LAI values were found for defining B3-B4.")
            b3_lower_threshold = float(np.nanpercentile(positive_values, RESTORATION_B3_PERCENTILE))
            b3_rule = (
                f">= positive-Delta-LAI percentile "
                f"{RESTORATION_B3_PERCENTILE:.1f} ({b3_lower_threshold:.6g})"
            )
        else:
            b3_lower_threshold = float(RESTORATION_B3_LOWER_THRESHOLD)
            b3_rule = f">= fixed B3 lower boundary ({b3_lower_threshold:.6g})"

        print(f"High-intensity restoration area (B3-B4): Delta LAI {b3_rule}")

        context_definitions = [
            (CONTEXT_LABELS[0], np.isfinite(baseline_wtd),
             baseline_wtd < SHALLOW_WTD_THRESHOLD_M,
             f"baseline WTD < {SHALLOW_WTD_THRESHOLD_M:g} m"),
            (CONTEXT_LABELS[1], np.isfinite(vegetation_restoration),
             vegetation_restoration >= b3_lower_threshold,
             f"Delta LAI {b3_rule}"),
            (CONTEXT_LABELS[2], np.isfinite(irrigation),
             irrigation > IRRIGATION_THRESHOLD,
             f"irrigation > {IRRIGATION_THRESHOLD:g}"),
            (CONTEXT_LABELS[3], np.isfinite(mining_distance_km),
             mining_distance_km <= NEAR_MINING_DISTANCE_KM,
             f"distance to nearest mine <= {NEAR_MINING_DISTANCE_KM:g} km"),
        ]

        overlap_percent = np.full((len(RISK_ORDER), len(context_definitions)), np.nan, dtype=float)
        median_delta_wtd = np.full_like(overlap_percent, np.nan)
        records = []

        for j, (context_label, context_valid, context_mask, context_rule) in enumerate(context_definitions):
            denominator_mask = (
                np.isfinite(risk_map)
                & np.isfinite(combined_delta_wtd)
                & context_valid
                & context_mask
            )
            denominator = int(np.sum(denominator_mask))
            for i, cls in enumerate(RISK_ORDER):
                overlap_mask = denominator_mask & (risk_map == cls)
                overlap_count = int(np.sum(overlap_mask))
                pct = 100.0 * overlap_count / denominator if denominator > 0 else np.nan
                median_value = (
                    float(np.nanmedian(combined_delta_wtd[overlap_mask]))
                    if overlap_count > 0 else np.nan
                )
                overlap_percent[i, j] = pct
                median_delta_wtd[i, j] = median_value
                records.append({
                    "class_code": cls,
                    "class_name": RISK_NAMES[cls],
                    "context": context_label.replace("\n", " "),
                    "context_definition": context_rule,
                    "valid_context_pixels": denominator,
                    "overlap_pixels": overlap_count,
                    "risk_class_percent_within_context": pct,
                    "median_combined_delta_WTD_m_in_overlap": median_value,
                })

        column_sums = np.nansum(overlap_percent, axis=0)
        for label, total in zip(CONTEXT_LABELS, column_sums):
            print(f"Risk-class percentage sum for {label.replace(chr(10), ' ')}: {total:.2f}%")

        return overlap_percent, median_delta_wtd, pd.DataFrame(records)


    # 7. Plot helpers
    def style_common_axis(ax):
        ax.tick_params(axis="both", direction="out", length=3.0, width=0.8,
                       labelsize=FONT_TICK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


    def draw_dual_response_boxplot(ax, risk_map, combined_values, nonlinear_values):
        combined_data = []
        nonlinear_data = []
        for cls in RISK_ORDER:
            combined = combined_values[(risk_map == cls) & np.isfinite(combined_values)]
            nonlinear = nonlinear_values[(risk_map == cls) & np.isfinite(nonlinear_values)]
            combined_data.append(combined if combined.size else np.array([np.nan]))
            nonlinear_data.append(nonlinear if nonlinear.size else np.array([np.nan]))

        x_positions = np.arange(len(RISK_ORDER))
        combined_positions = x_positions - 0.17
        nonlinear_positions = x_positions + 0.17

        combined_bp = ax.boxplot(
            combined_data, positions=combined_positions, widths=0.28, vert=True,
            patch_artist=True, showfliers=False, whis=1.5,
            medianprops=dict(color="black", linewidth=1.3),
            boxprops=dict(color="black", linewidth=0.8),
            whiskerprops=dict(color="black", linewidth=0.8),
            capprops=dict(color="black", linewidth=0.8)
        )
        for patch, cls in zip(combined_bp["boxes"], RISK_ORDER):
            patch.set_facecolor(risk_colors[cls])

        nonlinear_ax = ax.twinx()
        nonlinear_bp = nonlinear_ax.boxplot(
            nonlinear_data, positions=nonlinear_positions, widths=0.28, vert=True,
            patch_artist=True, showfliers=False, whis=1.5,
            medianprops=dict(color="black", linewidth=1.3),
            boxprops=dict(color="black", linewidth=0.8),
            whiskerprops=dict(color="black", linewidth=0.8),
            capprops=dict(color="black", linewidth=0.8)
        )
        for patch, cls in zip(nonlinear_bp["boxes"], RISK_ORDER):
            patch.set_facecolor(risk_colors[cls])
            patch.set_alpha(0.48)
            patch.set_hatch("///")

        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            [RISK_SHORT_LABELS[c] for c in RISK_ORDER],
            fontsize=FONT_TICK - 2,
            rotation=25,
            ha="right",
            rotation_mode="anchor"
        )
        ax.set_xlim(-0.5, len(RISK_ORDER) - 0.5)
        nonlinear_ax.set_xlim(-0.5, len(RISK_ORDER) - 0.5)

        ax.set_ylabel("Combined $\\Delta$WTD (m)", fontsize=FONT_AXIS_LABEL)
        nonlinear_ax.set_ylabel("Nonlinear residual (m)", fontsize=FONT_AXIS_LABEL)
        ax.axhline(0, color="0.35", linewidth=0.9, linestyle="--", zorder=0)
        nonlinear_ax.axhline(0, color="0.45", linewidth=0.8, linestyle="--", zorder=0)
        nonlinear_ax.axhline(NONLINEAR_THRESHOLD, color="#C0392B", linewidth=1.0, linestyle=":")
        nonlinear_ax.axhline(-NONLINEAR_THRESHOLD, color="#2874A6", linewidth=1.0, linestyle=":")

        ax.tick_params(axis="both", direction="out", length=3.0, width=0.8, labelsize=FONT_TICK)
        nonlinear_ax.tick_params(axis="y", direction="out", length=3.0, width=0.8, labelsize=FONT_TICK)
        ax.spines["top"].set_visible(False)
        nonlinear_ax.spines["top"].set_visible(False)
        draw_panel_label(ax, "(b)")


    def draw_risk_context_bubble_panel(ax, overlap_percent, median_delta_wtd):
        finite_medians = median_delta_wtd[np.isfinite(median_delta_wtd)]
        color_limit = (
            0.10 if finite_medians.size == 0
            else max(0.05, float(np.nanpercentile(np.abs(finite_medians), 95)))
        )
        color_norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
        color_map = plt.get_cmap("RdBu_r")
        scatter_handle = None

        for i, cls in enumerate(RISK_ORDER):
            for j, _ in enumerate(CONTEXT_LABELS):
                pct = overlap_percent[i, j]
                median_value = median_delta_wtd[i, j]
                if not np.isfinite(pct) or pct <= 0 or not np.isfinite(median_value):
                    ax.text(i, j, "0.0%" if np.isfinite(pct) else "NA",
                            ha="center", va="center", fontsize=FONT_TEXT - 2, color="0.45")
                    continue

                bubble_size = BUBBLE_MIN_SIZE + BUBBLE_SIZE_SCALE * pct
                scatter_handle = ax.scatter(
                    i, j, s=bubble_size, c=[median_value],
                    cmap=color_map, norm=color_norm,
                    edgecolors="black", linewidths=0.7, zorder=3
                )

                move_upper_right = (j == len(CONTEXT_LABELS) - 1 and i in (0, 1))
                text_x = (i + (0.28 if i == 0 else 0.18)) if move_upper_right else i
                text_y = j - 0.12 if move_upper_right else j
                ax.text(
                    text_x, text_y, f"{pct:.1f}%",
                    ha="left" if move_upper_right else "center",
                    va="bottom" if move_upper_right else "center",
                    fontsize=FONT_TEXT - 1, color="black", fontweight="bold", zorder=4
                )

        ax.set_xticks(np.arange(len(RISK_ORDER)))
        ax.set_xticklabels(
            [RISK_SHORT_LABELS[c] for c in RISK_ORDER],
            fontsize=FONT_TICK - 2,
            rotation=25,
            ha="right",
            rotation_mode="anchor"
        )
        ax.set_yticks(np.arange(len(CONTEXT_LABELS)))
        ax.set_yticklabels(CONTEXT_LABELS, fontsize=FONT_TICK, ha="right",
                           multialignment="right")
        ax.set_xlim(-0.5, len(RISK_ORDER) - 0.5)
        ax.set_ylim(len(CONTEXT_LABELS) - 0.5, -0.5)

        ax.set_xticks(np.arange(-0.5, len(RISK_ORDER), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CONTEXT_LABELS), 1), minor=True)
        ax.grid(which="minor", color="0.82", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", direction="out", length=3.0, width=0.8, labelsize=FONT_TICK)

        draw_panel_label(ax, "(c)", x=0.005, y=0.995)
        return scatter_handle


    # 8. Read data and calculate statistics (inside MUUS)
    print("Reading Figure 16 inputs...")

    risk_map, risk_profile, risk_bounds = read_reference_raster(risk_smooth_tif)
    risk_map = current_final.copy()
    risk_crs = risk_profile.get("crs")
    risk_extent = [risk_bounds.left, risk_bounds.right,
                   risk_bounds.bottom, risk_bounds.top]

    boundary_wgs = read_boundary_wgs(boundary_shp)
    inside_mask = build_inside_mask(risk_map.shape, risk_profile, boundary_wgs)
    print(f"Boundary pixels: {inside_mask.sum()} / {inside_mask.size} "
          f"({inside_mask.sum() / inside_mask.size * 100:.2f}%)")

    combined_delta_wtd = current_D.copy()
    nonlinear_residual = current_R.copy()
    baseline_wtd = current_baseline.copy()
    vegetation_restoration = read_driver_grid_to_reference(vegetation_restoration_file, risk_profile)
    irrigation = read_driver_grid_to_reference(irrigation_file, risk_profile)
    mining_distance_km = get_mining_distance(risk_profile)

    # Mask data to the MUUS boundary.
    risk_map = np.where(inside_mask, risk_map, np.nan)
    combined_delta_wtd = np.where(inside_mask, combined_delta_wtd, np.nan)
    nonlinear_residual = np.where(inside_mask, nonlinear_residual, np.nan)
    baseline_wtd = np.where(inside_mask, baseline_wtd, np.nan)
    vegetation_restoration = np.where(inside_mask, vegetation_restoration, np.nan)
    irrigation = np.where(inside_mask, irrigation, np.nan)
    mining_distance_km = np.where(inside_mask, mining_distance_km, np.nan)

    risk_boundary = (
        boundary_wgs.to_crs(risk_crs)
        if risk_crs is not None else boundary_wgs.copy()
    )

    class_stats_df = class_distribution_statistics(risk_map, combined_delta_wtd, nonlinear_residual)
    context_overlap, context_median_delta, context_df = risk_context_statistics(
        risk_map=risk_map,
        combined_delta_wtd=combined_delta_wtd,
        baseline_wtd=baseline_wtd,
        vegetation_restoration=vegetation_restoration,
        irrigation=irrigation,
        mining_distance_km=mining_distance_km,
    )

    class_stats_df.to_csv(
        os.path.join(fig15_output_dir, "Fig16_class_response_statistics.csv"),
        index=False, encoding="utf-8-sig"
    )
    context_df.to_csv(
        os.path.join(fig15_output_dir, "Fig16_response_context_bubble_statistics.csv"),
        index=False, encoding="utf-8-sig"
    )


    # 9. Create Figure 16
    print("Plotting Figure 16...")

    fig = plt.figure(figsize=(13.0, 10.8), dpi=RESPONSE_FIGURE_DPI)
    outer = fig.add_gridspec(
        nrows=2, ncols=2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.02, 0.98],
        hspace=0.35, wspace=0.22
    )

    ax_a = fig.add_subplot(outer[0, 0])
    ax_a_leg = fig.add_subplot(outer[1, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, 1], sharex=ax_b)

    risk_map_plot = np.where(inside_mask, risk_map, np.nan)
    ax_a.imshow(
        risk_map_plot, cmap=risk_cmap, norm=risk_norm,
        extent=risk_extent, origin="upper", interpolation="nearest"
    )
    risk_boundary.boundary.plot(ax=ax_a, color="black", linewidth=0.9, zorder=5)

    draw_panel_label(ax_a, "(a)", x=0.01, y=0.98, fontsize=FONT_PANEL)
    ax_a.set_xlim(risk_bounds.left, risk_bounds.right)
    ax_a.set_ylim(risk_bounds.bottom, risk_bounds.top)
    set_risk_map_ticks(ax_a, risk_bounds, risk_crs, fontsize=FONT_TICK)
    ax_a.set_title("")
    ax_a.set_xlabel("")
    ax_a.set_ylabel("")
    ax_a.tick_params(axis="both", direction="out", length=3.0, width=0.8, labelsize=FONT_TICK)

    add_risk_area_pie(ax_a, risk_map)

    ax_a_leg.axis("off")
    ax_a_leg.legend(
        handles=risk_legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.38, 1.02),
        frameon=True, framealpha=0.95, edgecolor="black",
        fontsize=FONT_LEGEND,
        title="Groundwater-response classes",
        title_fontsize=FONT_LEGEND + 1,
        borderaxespad=0.0, labelspacing=0.78,
        handlelength=1.28, handleheight=0.95
    )

    draw_dual_response_boxplot(ax_b, risk_map, combined_delta_wtd, nonlinear_residual)

    bubble_scatter = draw_risk_context_bubble_panel(ax_c, context_overlap, context_median_delta)

    if bubble_scatter is not None:
        colorbar_ax = ax_c.inset_axes([1.035, 0.05, 0.025, 0.90])
        colorbar = fig.colorbar(bubble_scatter, cax=colorbar_ax, orientation="vertical")
        colorbar.set_label("Median combined $\\Delta$WTD (m)",
                           fontsize=FONT_AXIS_LABEL, labelpad=4)
        colorbar.ax.tick_params(axis="y", direction="out", length=3.0, width=0.8,
                                labelsize=FONT_TICK - 1)

    plt.savefig(output_png, dpi=RESPONSE_FIGURE_DPI, bbox_inches="tight")
    plt.savefig(output_pdf, dpi=RESPONSE_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_png}")
    print(f"Saved: {output_pdf}")
    print("Figure 16 outputs saved.")
    import json
    with open(os.path.join(fig15_output_dir, "figure16_context_audit.json"), "w", encoding="utf-8") as f:
        json.dump({"vegetation_input":os.path.abspath(vegetation_restoration_file),
                   "irrigation_input":os.path.abspath(irrigation_file),
                   "distance_source": (os.path.abspath(RESPONSE_DISTANCE_SOURCE_TIF) if RESPONSE_DISTANCE_SOURCE_TIF is not None else os.path.abspath(mining_sites_file)),
                   "distance_method": ("provided raster" if RESPONSE_DISTANCE_SOURCE_TIF is not None else "nearest mine distance, EPSG:32649"),
                   "baseline":"S2 from current run", "nonlinear_threshold_m": NONLINEAR_THRESHOLD,
                   "driver_flip_y":DRIVER_GRID_FLIP_Y,
                   "high_restoration_definition":context_df.loc[context_df["context"].str.contains("High-intensity"),"context_definition"].iloc[0]},
                  f,indent=2)


if RUN_RESPONSE_CLASSIFICATION and PLOT_RESPONSE_FIGURE:
    plot_current_response_figure(response_output_dir, boundary_shp, irrigation_file,
                                 combined_response_S8_minus_S2, baseline_nonlinear_residual,
                                 S2, response_final)
