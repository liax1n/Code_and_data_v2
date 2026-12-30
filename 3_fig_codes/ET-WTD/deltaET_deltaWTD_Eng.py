import os
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
import geopandas as gpd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import pearsonr, spearmanr
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'

# File paths
input_dir = r"."
driver_dir = os.path.join(input_dir, "0_driver_csv")
et_dir = os.path.join(input_dir, "2_ET_tif")
wtd_dir = os.path.join(input_dir, "2_WTD_tif")
out_dir = r"dertaET_dertaWTD"
shp_file = os.path.join(input_dir, "boundary", "MUUS.shp")

os.makedirs(out_dir, exist_ok=True)

lai_file = os.path.join(driver_dir, "1_diff_2019_2000.tif")
irr_file = os.path.join(driver_dir, "2_irrigation.tif")

et1_file = os.path.join(et_dir, "ET_daily_all1.tif")
et2_file = os.path.join(et_dir, "ET_daily_all2.tif")
et3_file = os.path.join(et_dir, "ET_daily_all3.tif")

wtd1_file = os.path.join(wtd_dir, "WTD_daily_all1.tif")
wtd2_file = os.path.join(wtd_dir, "WTD_daily_all2.tif")
wtd3_file = os.path.join(wtd_dir, "WTD_daily_all3.tif")

# Parameters
lon_min, lon_max = 107.3, 110.6
lat_min, lat_max = 37.4, 39.4
bounds = (lon_min, lat_min, lon_max, lat_max)

n_bins_lai = 4
n_bins_irr = 4

max_points_plot = 50000
wtd_threshold = 0.1
colorbar_anchor = 0.9

line_var = "WTD"

# Axis limits and ticks for panels (a) and (b)
a_xlim = (-2, 2)
a_xticks = [-2, -1, 0, 1, 2]
a_ylim = (-200, 200)
a_yticks = [-200, -100, 0, 100, 200]

b_xlim = (-2, 2)
b_xticks = [-2, -1, 0, 1, 2]
b_ylim = (-100, 100)
b_yticks = [-100, -50, 0, 50, 100]

# Utility functions
def read_crop_tif(path, bounds):
    with rasterio.open(path) as src:
        window = from_bounds(*bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()

        data = src.read(1, window=window).astype(np.float32)
        transform = src.window_transform(window)
        meta = src.meta.copy()
        nodata = src.nodata

        if nodata is not None:
            data[data == nodata] = np.nan

        meta.update({
            "height": data.shape[0],
            "width": data.shape[1],
            "transform": transform,
            "count": 1,
            "dtype": "float32"
        })
    return data, transform, meta


def save_tif(path, data, meta, nodata_value=np.nan):
    out_meta = meta.copy()
    out_meta.update(dtype="float32", nodata=nodata_value, count=1)
    with rasterio.open(path, "w", **out_meta) as dst:
        dst.write(data.astype(np.float32), 1)


def save_tif_int(path, data, meta, nodata_value=-9999):
    out_meta = meta.copy()
    out_meta.update(dtype="int16", nodata=nodata_value, count=1)
    with rasterio.open(path, "w", **out_meta) as dst:
        dst.write(data.astype(np.int16), 1)


def check_same_shape(*arrays):
    shapes = [a.shape for a in arrays]
    if len(set(shapes)) != 1:
        raise ValueError(f"Input raster shapes differ: {shapes}")


def robust_sample(x, y, c, max_points=50000, seed=42):
    n = len(x)
    if n <= max_points:
        return x, y, c
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return x[idx], y[idx], c[idx]


def quadrant_masks(x, y):
    q1 = (x > 0) & (y > 0)
    q2 = (x < 0) & (y > 0)
    q3 = (x < 0) & (y < 0)
    q4 = (x > 0) & (y < 0)
    return q1, q2, q3, q4


def quadrant_stats(x, y, driver, scenario_name):
    q1, q2, q3, q4 = quadrant_masks(x, y)
    masks = {"Q1(+,+)": q1, "Q2(-,+)": q2, "Q3(-,-)": q3, "Q4(+,-)": q4}

    rows = []
    total = len(x)

    for qname, mask in masks.items():
        count = np.sum(mask)
        pct = 100 * count / total if total > 0 else np.nan

        if count > 0:
            rows.append({
                "scenario": scenario_name,
                "quadrant": qname,
                "count": int(count),
                "percent": pct,
                "driver_mean": float(np.nanmean(driver[mask])),
                "driver_std": float(np.nanstd(driver[mask])),
                "deltaWTD_mean": float(np.nanmean(x[mask])),
                "deltaWTD_std": float(np.nanstd(x[mask])),
                "deltaET_mean": float(np.nanmean(y[mask])),
                "deltaET_std": float(np.nanstd(y[mask])),
            })
        else:
            rows.append({
                "scenario": scenario_name,
                "quadrant": qname,
                "count": 0,
                "percent": 0.0,
                "driver_mean": np.nan,
                "driver_std": np.nan,
                "deltaWTD_mean": np.nan,
                "deltaWTD_std": np.nan,
                "deltaET_mean": np.nan,
                "deltaET_std": np.nan,
            })

    return pd.DataFrame(rows)


def optional_correlation(x, y):
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return pr, pp, sr, sp


def make_bins(driver, n_bins=4):
    valid = ~np.isnan(driver)
    values = driver[valid]

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(values, quantiles)
    edges = np.unique(edges)

    if len(edges) - 1 < n_bins:
        edges = np.linspace(np.nanmin(values), np.nanmax(values), n_bins + 1)

    return edges


def assign_bin(values, edges):
    idx = np.digitize(values, edges[1:-1], right=True) + 1
    return idx


def summarize_binned_stats(x, y, driver, scenario_name, n_bins=4):
    edges = make_bins(driver, n_bins=n_bins)
    bin_id = assign_bin(driver, edges)
    total = len(driver)

    rows = []

    for i in range(1, len(edges)):
        mask = (bin_id == i)
        count = np.sum(mask)

        if count == 0:
            continue

        xg = x[mask]
        yg = y[mask]
        dg = driver[mask]

        q1, q2, q3, q4 = quadrant_masks(xg, yg)
        q_dict = {
            "Q1(+,+)": np.sum(q1),
            "Q2(-,+)": np.sum(q2),
            "Q3(-,-)": np.sum(q3),
            "Q4(+,-)": np.sum(q4)
        }

        rows.append({
            "scenario": scenario_name,
            "bin": i,
            "bin_min": float(edges[i - 1]),
            "bin_max": float(edges[i]),
            "count": int(count),
            "percent_total": 100 * count / total,
            "driver_mean": float(np.nanmean(dg)),
            "driver_std": float(np.nanstd(dg)),
            "deltaET_mean": float(np.nanmean(yg)),
            "deltaET_std": float(np.nanstd(yg)),
            "deltaWTD_mean": float(np.nanmean(xg)),
            "deltaWTD_std": float(np.nanstd(xg)),
            "Q1_percent": 100 * q_dict["Q1(+,+)"] / count,
            "Q2_percent": 100 * q_dict["Q2(-,+)"] / count,
            "Q3_percent": 100 * q_dict["Q3(-,-)"] / count,
            "Q4_percent": 100 * q_dict["Q4(+,-)"] / count,
            "dominant_quadrant": max(q_dict, key=q_dict.get)
        })

    return pd.DataFrame(rows), edges


def classify_quadrant_map(delta_wtd, delta_et, valid_mask, threshold):
    out = np.zeros(delta_wtd.shape, dtype=np.int16)

    mask = (
        valid_mask &
        ~np.isnan(delta_wtd) &
        ~np.isnan(delta_et) &
        (np.abs(delta_wtd) > threshold)
    )

    q1 = mask & (delta_wtd > 0) & (delta_et > 0)
    q2 = mask & (delta_wtd < 0) & (delta_et > 0)
    q3 = mask & (delta_wtd < 0) & (delta_et < 0)
    q4 = mask & (delta_wtd > 0) & (delta_et < 0)

    out[q1] = 1
    out[q2] = 2
    out[q3] = 3
    out[q4] = 4

    return out


def plot_quadrant_map(arr, title, save_path, extent):
    cmap = ListedColormap([
        "#ffffff",
        "#d73027",
        "#fc8d59",
        "#4575b4",
        "#91bfdb",
    ])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    im = ax.imshow(arr, cmap=cmap, norm=norm, origin="upper", extent=extent)

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Longitude (°E)", fontsize=13)
    ax.set_ylabel("Latitude (°N)", fontsize=13)
    ax.tick_params(labelsize=12)

    cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels([
        "Not used",
        "Q1 (+,+)",
        "Q2 (-,+)",
        "Q3 (-,-)",
        "Q4 (+,-)"
    ])
    cbar.ax.tick_params(labelsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def add_quadrant_labels(ax, p1, p2, p3, p4, fontsize=12):
    ax.text(0.78, 0.84, f"Q1 (+,+)\n({p1:.1f}%)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="red", linespacing=1.6)
    ax.text(0.22, 0.84, f"Q2 (-,+)\n({p2:.1f}%)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="red", linespacing=1.6)
    ax.text(0.22, 0.16, f"Q3 (-,-)\n({p3:.1f}%)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="red", linespacing=1.6)
    ax.text(0.78, 0.16, f"Q4 (+,-)\n({p4:.1f}%)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="red", linespacing=1.6)


def annotate_stacked_bars(ax, q_arrays, x_positions):
    q_names = ["Q1", "Q2", "Q3", "Q4"]

    for i in range(len(x_positions)):
        vals = [q_arrays["Q1"][i], q_arrays["Q2"][i], q_arrays["Q3"][i], q_arrays["Q4"][i]]
        max_idx = int(np.argmax(vals))

        bottoms = 0.0
        for j, (qname, val) in enumerate(zip(q_names, vals)):
            if val <= 4:
                bottoms += val
                continue

            y_center = bottoms + val / 2.0

            if j == max_idx:
                txt = f"{qname}\n({val:.1f}%)"
            else:
                txt = qname

            ax.text(
                x_positions[i], y_center, txt,
                ha="center", va="center",
                fontsize=12, color="black", fontweight="bold", linespacing=1.0
            )
            bottoms += val


def plot_stacked_with_line(ax, df, title, xlabel_name, line_var="WTD"):
    labels = [f"B{int(i)}" for i in df["bin"]]
    x = np.arange(len(labels))

    q1 = df["Q1_percent"].values
    q2 = df["Q2_percent"].values
    q3 = df["Q3_percent"].values
    q4 = df["Q4_percent"].values

    colors = {
        "Q1": "#e7a4a1",
        "Q2": "#f3c78a",
        "Q3": "#9db7d5",
        "Q4": "#d7e6f5"
    }

    ax.bar(x, q1, color=colors["Q1"], label="Q1 (+,+)")
    ax.bar(x, q2, bottom=q1, color=colors["Q2"], label="Q2 (-,+)")
    ax.bar(x, q3, bottom=q1 + q2, color=colors["Q3"], label="Q3 (-,-)")
    ax.bar(x, q4, bottom=q1 + q2 + q3, color=colors["Q4"], label="Q4 (+,-)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Quadrant proportion (%)", fontsize=13)
    ax.set_xlabel(xlabel_name, fontsize=13)
    ax.set_title(title, fontsize=15)
    ax.tick_params(labelsize=12)

    q_arrays = {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}
    annotate_stacked_bars(ax, q_arrays, x)

    ax2 = ax.twinx()
    if line_var.upper() == "WTD":
        yline = df["deltaWTD_mean"].values
        ax2.set_ylabel("Mean ΔWTD (m)", fontsize=13)
    else:
        yline = df["deltaET_mean"].values
        ax2.set_ylabel("Mean ΔET (mm year$^{-1}$)", fontsize=13)

    ax2.plot(
        x, yline,
        color="gray",
        linestyle="--",
        marker="o",
        linewidth=1.8,
        markersize=5
    )
    ax2.tick_params(labelsize=12)

    return ax, ax2


# Read drivers and rasterize the study area boundary
lai, transform, meta = read_crop_tif(lai_file, bounds)
irr, _, _ = read_crop_tif(irr_file, bounds)

boundary = gpd.read_file(shp_file)
raster_crs = meta.get("crs", None)
if boundary.crs is not None and raster_crs is not None and boundary.crs != raster_crs:
    boundary = boundary.to_crs(raster_crs)

inside = rasterize(
    [(geom, 1) for geom in boundary.geometry],
    out_shape=lai.shape,
    transform=transform,
    fill=0,
    all_touched=False,
    dtype=np.uint8
).astype(bool)

print(f"Boundary pixels: {inside.sum()} / {inside.size} "
      f"({inside.sum() / inside.size * 100:.2f}%)")

lai_masked = lai.copy()
lai_masked[(lai_masked <= 0) | np.isnan(lai_masked) | (~inside)] = np.nan

irr_masked = irr.copy()
irr_masked[(irr_masked <= 0) | np.isnan(irr_masked) | (~inside)] = np.nan

# Read ET and calculate differences
et1, _, et_meta = read_crop_tif(et1_file, bounds)
et2, _, _ = read_crop_tif(et2_file, bounds)
et3, _, _ = read_crop_tif(et3_file, bounds)

check_same_shape(et1, et2, et3, lai_masked, irr_masked)

# Vegetation restoration: S1 - S2; irrigation: S3 - S1.
delta_et_veg = et1 - et2
delta_et_irr = et3 - et1

# Read WTD and calculate differences
wtd1, _, wtd_meta = read_crop_tif(wtd1_file, bounds)
wtd2, _, _ = read_crop_tif(wtd2_file, bounds)
wtd3, _, _ = read_crop_tif(wtd3_file, bounds)

check_same_shape(wtd1, wtd2, wtd3, delta_et_veg, delta_et_irr)

# Vegetation restoration: S1 - S2; irrigation: S3 - S1.
delta_wtd_veg = wtd1 - wtd2
delta_wtd_irr = wtd3 - wtd1

# Save difference GeoTIFFs
save_tif(os.path.join(out_dir, "delta_ET_veg.tif"), delta_et_veg, et_meta)
save_tif(os.path.join(out_dir, "delta_ET_irrigation.tif"), delta_et_irr, et_meta)
save_tif(os.path.join(out_dir, "delta_WTD_veg.tif"), delta_wtd_veg, wtd_meta)
save_tif(os.path.join(out_dir, "delta_WTD_irrigation.tif"), delta_wtd_irr, wtd_meta)

# Prepare scatter data
veg_valid_plot = (
    ~np.isnan(lai_masked) &
    ~np.isnan(delta_et_veg) &
    ~np.isnan(delta_wtd_veg)
)
x_veg_plot_all = delta_wtd_veg[veg_valid_plot]
y_veg_plot_all = delta_et_veg[veg_valid_plot]
c_veg_plot_all = lai_masked[veg_valid_plot]

veg_valid_stats = (
    ~np.isnan(lai_masked) &
    ~np.isnan(delta_et_veg) &
    ~np.isnan(delta_wtd_veg) &
    (np.abs(delta_wtd_veg) > wtd_threshold)
)
x_veg_stats = delta_wtd_veg[veg_valid_stats]
y_veg_stats = delta_et_veg[veg_valid_stats]
c_veg_stats = lai_masked[veg_valid_stats]

irr_valid_plot = (
    ~np.isnan(irr_masked) &
    ~np.isnan(delta_et_irr) &
    ~np.isnan(delta_wtd_irr)
)
x_irr_plot_all = delta_wtd_irr[irr_valid_plot]
y_irr_plot_all = delta_et_irr[irr_valid_plot]
c_irr_plot_all = irr_masked[irr_valid_plot]

irr_valid_stats = (
    ~np.isnan(irr_masked) &
    ~np.isnan(delta_et_irr) &
    ~np.isnan(delta_wtd_irr) &
    (np.abs(delta_wtd_irr) > wtd_threshold)
)
x_irr_stats = delta_wtd_irr[irr_valid_stats]
y_irr_stats = delta_et_irr[irr_valid_stats]
c_irr_stats = irr_masked[irr_valid_stats]

# Quadrant statistics
veg_stats_df = quadrant_stats(x_veg_stats, y_veg_stats, c_veg_stats, "Vegetation restoration")
irr_stats_df = quadrant_stats(x_irr_stats, y_irr_stats, c_irr_stats, "Agricultural irrigation")

veg_stats_df.to_csv(
    os.path.join(out_dir, "quadrant_stats_vegetation_threshold.csv"),
    index=False, encoding="utf-8-sig"
)
irr_stats_df.to_csv(
    os.path.join(out_dir, "quadrant_stats_irrigation_threshold.csv"),
    index=False, encoding="utf-8-sig"
)

# Bin statistics
veg_binned_df, veg_edges = summarize_binned_stats(
    x_veg_stats, y_veg_stats, c_veg_stats,
    scenario_name="Vegetation restoration",
    n_bins=n_bins_lai
)
irr_binned_df, irr_edges = summarize_binned_stats(
    x_irr_stats, y_irr_stats, c_irr_stats,
    scenario_name="Agricultural irrigation",
    n_bins=n_bins_irr
)

veg_binned_df.to_csv(
    os.path.join(out_dir, "binned_stats_vegetation_threshold.csv"),
    index=False, encoding="utf-8-sig"
)
irr_binned_df.to_csv(
    os.path.join(out_dir, "binned_stats_irrigation_threshold.csv"),
    index=False, encoding="utf-8-sig"
)

# Correlation analysis
veg_pr, veg_pp, veg_sr, veg_sp = optional_correlation(x_veg_stats, y_veg_stats)
irr_pr, irr_pp, irr_sr, irr_sp = optional_correlation(x_irr_stats, y_irr_stats)

with open(os.path.join(out_dir, "correlation_summary_threshold.txt"), "w", encoding="utf-8") as f:
    f.write(f"WTD threshold for statistics: |ΔWTD| > {wtd_threshold}\n")
    f.write("Region: MUUS boundary (inside only)\n")
    f.write("Delta convention: vegetation = S1 - S2; irrigation = S3 - S1\n\n")
    f.write("Vegetation restoration\n")
    f.write(f"Pearson r = {veg_pr:.4f}, p = {veg_pp:.4e}\n")
    f.write(f"Spearman rho = {veg_sr:.4f}, p = {veg_sp:.4e}\n\n")
    f.write("Agricultural irrigation\n")
    f.write(f"Pearson r = {irr_pr:.4f}, p = {irr_pp:.4e}\n")
    f.write(f"Spearman rho = {irr_sr:.4f}, p = {irr_sp:.4e}\n")

# Plot sampling
x_veg_plot, y_veg_plot, c_veg_plot = robust_sample(
    x_veg_plot_all, y_veg_plot_all, c_veg_plot_all, max_points=max_points_plot
)
x_irr_plot, y_irr_plot, c_irr_plot = robust_sample(
    x_irr_plot_all, y_irr_plot_all, c_irr_plot_all, max_points=max_points_plot
)


def compute_quadrant_percent(x, y):
    q1, q2, q3, q4 = quadrant_masks(x, y)
    total = len(x)

    p1 = 100 * np.sum(q1) / total
    p2 = 100 * np.sum(q2) / total
    p3 = 100 * np.sum(q3) / total
    p4 = 100 * np.sum(q4) / total

    return p1, p2, p3, p4


veg_p1, veg_p2, veg_p3, veg_p4 = compute_quadrant_percent(x_veg_plot, y_veg_plot)
irr_p1, irr_p2, irr_p3, irr_p4 = compute_quadrant_percent(x_irr_plot, y_irr_plot)

# Four-panel figure
fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)

sc1 = axes[0, 0].scatter(
    x_veg_plot, y_veg_plot,
    c=c_veg_plot,
    cmap="plasma_r",
    s=8,
    alpha=0.7,
    edgecolors="none"
)

axes[0, 0].set_xlim(*a_xlim)
axes[0, 0].set_xticks(a_xticks)
axes[0, 0].set_ylim(*a_ylim)
axes[0, 0].set_yticks(a_yticks)

axes[0, 0].axhline(0, color='gray', linewidth=0.8, linestyle='--')
axes[0, 0].axvline(0, color='gray', linewidth=0.8, linestyle='--')
axes[0, 0].set_xlabel("ΔWTD (m)", fontsize=15)
axes[0, 0].set_ylabel("ΔET (mm year$^{-1}$)", fontsize=15)
axes[0, 0].set_title("(a) Vegetation restoration scenario", fontsize=16)

add_quadrant_labels(axes[0, 0], veg_p1, veg_p2, veg_p3, veg_p4, fontsize=13)

cax1 = inset_axes(
    axes[0, 0],
    width="4%",
    height="33%",
    loc='upper right',
    bbox_to_anchor=(0, 0, colorbar_anchor, colorbar_anchor),
    bbox_transform=axes[0, 0].transAxes,
    borderpad=0
)
cb1 = plt.colorbar(sc1, cax=cax1)
cb1.ax.tick_params(labelsize=10)
cb1.ax.set_title("LAI change", fontsize=12, pad=4)

sc2 = axes[0, 1].scatter(
    x_irr_plot, y_irr_plot,
    c=c_irr_plot,
    cmap="plasma_r",
    s=8,
    alpha=0.7,
    edgecolors="none"
)

axes[0, 1].set_xlim(*b_xlim)
axes[0, 1].set_xticks(b_xticks)
axes[0, 1].set_ylim(*b_ylim)
axes[0, 1].set_yticks(b_yticks)

axes[0, 1].axhline(0, color='gray', linewidth=0.8, linestyle='--')
axes[0, 1].axvline(0, color='gray', linewidth=0.8, linestyle='--')
axes[0, 1].set_xlabel("ΔWTD (m)", fontsize=15)
axes[0, 1].set_ylabel("ΔET (mm year$^{-1}$)", fontsize=15)
axes[0, 1].set_title("(b) Agricultural irrigation scenario", fontsize=16)

add_quadrant_labels(axes[0, 1], irr_p1, irr_p2, irr_p3, irr_p4, fontsize=13)

cax2 = inset_axes(
    axes[0, 1],
    width="4%",
    height="33%",
    loc='upper right',
    bbox_to_anchor=(0, 0, colorbar_anchor, colorbar_anchor),
    bbox_transform=axes[0, 1].transAxes,
    borderpad=0
)
cb2 = plt.colorbar(sc2, cax=cax2)
cb2.ax.tick_params(labelsize=11)
cb2.ax.set_title("Irrigation\n(mm/month)", fontsize=12, pad=4)

plot_stacked_with_line(
    axes[1, 0],
    veg_binned_df,
    title="(c) Quadrant composition across LAI bins",
    xlabel_name="LAI bins (B1–B4)",
    line_var=line_var
)

plot_stacked_with_line(
    axes[1, 1],
    irr_binned_df,
    title="(d) Quadrant composition across irrigation bins",
    xlabel_name="Irrigation bins (B1–B4)",
    line_var=line_var
)

for ax in axes.flat:
    ax.tick_params(labelsize=13)

plt.tight_layout()
fig_path = os.path.join(out_dir, "deltaET_deltaWTD_4panel_modified.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")

# 14. dominant quadrant spatial maps
veg_dom_map = classify_quadrant_map(
    delta_wtd_veg, delta_et_veg,
    valid_mask=~np.isnan(lai_masked),
    threshold=wtd_threshold
)

irr_dom_map = classify_quadrant_map(
    delta_wtd_irr, delta_et_irr,
    valid_mask=~np.isnan(irr_masked),
    threshold=wtd_threshold
)

save_tif_int(
    os.path.join(out_dir, "dominant_quadrant_vegetation.tif"),
    veg_dom_map, wtd_meta, nodata_value=-9999
)
save_tif_int(
    os.path.join(out_dir, "dominant_quadrant_irrigation.tif"),
    irr_dom_map, wtd_meta, nodata_value=-9999
)

extent = [lon_min, lon_max, lat_max, lat_min]

plot_quadrant_map(
    veg_dom_map,
    title="Dominant quadrant map under vegetation restoration",
    save_path=os.path.join(out_dir, "dominant_quadrant_map_vegetation.png"),
    extent=extent
)

plot_quadrant_map(
    irr_dom_map,
    title="Dominant quadrant map under agricultural irrigation",
    save_path=os.path.join(out_dir, "dominant_quadrant_map_irrigation.png"),
    extent=extent
)

# Output summary
print("Outputs saved:")
print("Four-panel figure:", fig_path)

print("\nDifference GeoTIFFs:")
print(os.path.join(out_dir, "delta_ET_veg.tif"))
print(os.path.join(out_dir, "delta_ET_irrigation.tif"))
print(os.path.join(out_dir, "delta_WTD_veg.tif"))
print(os.path.join(out_dir, "delta_WTD_irrigation.tif"))

print("\nQuadrant statistics (|ΔWTD| > threshold):")
print(os.path.join(out_dir, "quadrant_stats_vegetation_threshold.csv"))
print(os.path.join(out_dir, "quadrant_stats_irrigation_threshold.csv"))

print("\nBin statistics (|ΔWTD| > threshold):")
print(os.path.join(out_dir, "binned_stats_vegetation_threshold.csv"))
print(os.path.join(out_dir, "binned_stats_irrigation_threshold.csv"))

print("\nCorrelation statistics:")
print(os.path.join(out_dir, "correlation_summary_threshold.txt"))

print("\nDominant-quadrant maps:")
print(os.path.join(out_dir, "dominant_quadrant_map_vegetation.png"))
print(os.path.join(out_dir, "dominant_quadrant_map_irrigation.png"))