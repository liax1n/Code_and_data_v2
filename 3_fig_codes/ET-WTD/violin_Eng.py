import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import rasterio
from rasterio.features import rasterize
import geopandas as gpd

# Plot settings and file paths
plt.rcParams['font.family'] = 'Arial'

FONT_TITLE = 15
FONT_LABEL = 14
FONT_TICK = 12
FONT_LEGEND = 14
FONT_ANNOTATION = 10

input_dir = r"."
driver_dir = os.path.join(input_dir, "0_driver_csv")
in_root = os.path.join(input_dir, "3_all")
diff_root = r"./violin"
result_root = r"./violin8"
fig_root = r"./violin8"

# Study area boundary
shp_file = os.path.join(input_dir, "boundary", "MUUS.shp")

# Grid bounds for boundary rasterization.
lon_min, lon_max = 107.3, 110.6
lat_min, lat_max = 37.4, 39.4
bounds = (lon_min, lat_min, lon_max, lat_max)

seasons = ["annual", "flood", "nonflood"]

metrics = {
    "Upward hydraulic\ngradient proxy": "7_1_gradient_darcy",
    "Root-zone water\navailability": "7_2_rootzone_water_availability",
    "Transpiration demand\n(mm day$^{-1}$)": "7_3_veg_trans_mmday",
    "Sensible heat flux\n(W m$^{-2}$)": "7_4_sh",
    "Latent heat flux\n(W m$^{-2}$)": "7_5_lh",
}

colors = {
    "Upward hydraulic\ngradient proxy": "#4C78A8",
    "Root-zone water\navailability": "#59A14F",
    "Transpiration demand\n(mm day$^{-1}$)": "#F28E2B",
    "Sensible heat flux\n(W m$^{-2}$)": "#E15759",
    "Latent heat flux\n(W m$^{-2}$)": "#B07AA1",
}

bin_colors = {
    "B1": "#4C78A8",
    "B2": "#F28E2B",
    "B3": "#E15759",
    "B4": "#B07AA1",
}

season_colors = {
    "Flood season": "#5DA5DA",
    "Non-flood season": "#E15759",
}

scenario_info = {
    "Vegetation_restoration": {
        "title": "(a) Vegetation restoration scenario",
        "diff_file": "S1-S2.csv",
        "driver": os.path.join(driver_dir, "1_Vegetation_restoration.csv"),
    },
    "Irrigation_intensity": {
        "title": "(b) Agricultural irrigation scenario",
        "diff_file": "S3-S1.csv",
        "driver": os.path.join(driver_dir, "2_Irrigation_intensity.csv"),
    },
}

# Utility functions
def read_grid_csv(path):
    return pd.read_csv(path, header=None).values.astype(float)


def save_grid_csv(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(arr).to_csv(path, header=False, index=False)


def build_inside_mask_from_csv_shape(shape, bounds, shp_path):
    """
    Rasterize the boundary to the CSV grid.
    Use the grid bounds directly without a driver TIFF.
    """
    from rasterio.transform import from_bounds

    boundary = gpd.read_file(shp_path)
    crs_raster = "EPSG:4326"
    if boundary.crs is not None and boundary.crs.to_epsg() != 4326:
        boundary = boundary.to_crs(crs_raster)

    height, width = shape
    transform = from_bounds(
        bounds[0], bounds[1], bounds[2], bounds[3], width, height
    )

    inside = rasterize(
        [(geom, 1) for geom in boundary.geometry],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8
    ).astype(bool)

    return inside


def read_grid_csv_inside(path, inside_mask):
    arr = read_grid_csv(path)
    if arr.shape != inside_mask.shape:
        raise ValueError(
            f"CSV grid shape {arr.shape} differs from mask shape {inside_mask.shape}: {path}"
        )
    arr = arr.copy()
    arr[~inside_mask] = np.nan
    return arr


def make_equal_quartile_bins(driver_arr, inside_mask=None):
    valid = np.isfinite(driver_arr)
    if inside_mask is not None:
        valid = valid & inside_mask
    values = driver_arr[valid]

    order = np.argsort(values)
    labels = np.empty(values.size, dtype=int)

    n = values.size
    q1 = n // 4
    q2 = n // 2
    q3 = 3 * n // 4

    labels[order[:q1]] = 1
    labels[order[q1:q2]] = 2
    labels[order[q2:q3]] = 3
    labels[order[q3:]] = 4

    bin_arr = np.zeros(driver_arr.shape, dtype=int)
    bin_arr[valid] = labels
    return bin_arr


def calc_stats_by_bins(data_arr, bin_arr):
    rows = ["25%", "50%", "75%", "Mean"]
    cols = ["B1", "B2", "B3", "B4"]
    out = pd.DataFrame(index=rows, columns=cols, dtype=float)

    for b in range(1, 5):
        vals = data_arr[(bin_arr == b) & np.isfinite(data_arr)]
        if len(vals) == 0:
            continue
        out.loc["25%", f"B{b}"] = np.nanpercentile(vals, 25)
        out.loc["50%", f"B{b}"] = np.nanpercentile(vals, 50)
        out.loc["75%", f"B{b}"] = np.nanpercentile(vals, 75)
        out.loc["Mean", f"B{b}"] = np.nanmean(vals)

    return out


def calc_violin_summary_by_bins(data_arr, bin_arr):
    rows = ["Min", "Max", "Mean"]
    cols = ["B1", "B2", "B3", "B4"]

    out = pd.DataFrame(index=rows, columns=cols, dtype=float)

    for b in range(1, 5):
        vals = data_arr[(bin_arr == b) & np.isfinite(data_arr)]
        if len(vals) == 0:
            continue
        out.loc["Min", f"B{b}"] = np.nanmin(vals)
        out.loc["Max", f"B{b}"] = np.nanmax(vals)
        out.loc["Mean", f"B{b}"] = np.nanmean(vals)

    return out


def calc_half_violin_mean(flood_vals, nonflood_vals):
    out = pd.DataFrame(
        index=["Flood season", "Non-flood season"],
        columns=["Mean"],
        dtype=float
    )
    out.loc["Flood season", "Mean"] = np.nanmean(flood_vals)
    out.loc["Non-flood season", "Mean"] = np.nanmean(nonflood_vals)
    return out


# Data preparation
def get_box_data_for_plot(scn, season):
    diff_file = scenario_info[scn]["diff_file"]
    bin_arr = bin_maps[scn]

    plot_data = {}

    for metric_name, metric_folder in metrics.items():
        data_path = os.path.join(diff_root, season, metric_folder, diff_file)
        arr = read_grid_csv_inside(data_path, inside_mask)

        plot_data[metric_name] = []
        for b in range(1, 5):
            vals = arr[(bin_arr == b) & np.isfinite(arr)]
            plot_data[metric_name].append(vals)

    return plot_data


def get_season_compare_data_for_plot(scn):
    diff_file = scenario_info[scn]["diff_file"]
    plot_data = {}

    for metric_name, metric_folder in metrics.items():
        flood_path = os.path.join(diff_root, "flood", metric_folder, diff_file)
        nonflood_path = os.path.join(diff_root, "nonflood", metric_folder, diff_file)

        flood_arr = read_grid_csv_inside(flood_path, inside_mask)
        nonflood_arr = read_grid_csv_inside(nonflood_path, inside_mask)

        flood_vals = flood_arr[np.isfinite(flood_arr)]
        nonflood_vals = nonflood_arr[np.isfinite(nonflood_arr)]

        plot_data[metric_name] = {
            "flood": flood_vals,
            "nonflood": nonflood_vals,
        }

    return plot_data


# boxplot
def plot_multi_axis_grouped_box(ax, plot_data, title, show_legend=True, y_expand=1.0):
    variables = list(plot_data.keys())
    bins = ["B1", "B2", "B3", "B4"]

    x_centers = np.arange(1, len(variables) + 1)
    offsets = np.linspace(-0.24, 0.24, len(bins))
    width = 0.12

    axes = [ax]

    for i in range(1, len(variables)):
        ax_new = ax.twinx()
        ax_new.spines["right"].set_position(("axes", 1 + 0.075 * (i - 1)))
        ax_new.spines["right"].set_visible(True)
        axes.append(ax_new)

    for i, var in enumerate(variables):
        this_ax = axes[i]
        pos_center = x_centers[i]
        positions = pos_center + offsets
        values_list = plot_data[var]

        bp = this_ax.boxplot(
            values_list,
            positions=positions,
            widths=width,
            patch_artist=True,
            showmeans=False,
            showfliers=False,
            boxprops=dict(edgecolor="black", linewidth=1.2, alpha=0.65),
            medianprops=dict(color="black", linewidth=1.4),
            whiskerprops=dict(color="black", linewidth=1.1),
            capprops=dict(color="black", linewidth=1.1),
        )

        for patch, b in zip(bp["boxes"], bins):
            patch.set_facecolor(bin_colors[b])
            patch.set_edgecolor("black")
            patch.set_alpha(0.65)

        all_vals = np.concatenate([
            v[np.isfinite(v)] for v in values_list if len(v) > 0
        ])

        if len(all_vals) > 0:
            q1 = np.nanpercentile(all_vals, 25)
            q3 = np.nanpercentile(all_vals, 75)
            iqr = q3 - q1
            median = np.nanpercentile(all_vals, 50)

            if iqr == 0:
                vmin, vmax = np.nanpercentile(all_vals, 10), np.nanpercentile(all_vals, 90)
                max_abs = max(abs(vmin), abs(vmax))
            else:
                max_abs = max(abs(q1), abs(q3), abs(median)) + 1.5 * iqr

            if max_abs == 0:
                max_abs = 1e-6

            this_ax.set_ylim(-max_abs * y_expand, max_abs * y_expand)

            means = np.array([
                np.nanmean(v) if len(v) > 0 else np.nan
                for v in values_list
            ])

            this_ax.scatter(
                positions,
                means,
                marker="^",
                s=45,
                color="black",
                edgecolor="black",
                linewidth=0.8,
                zorder=5,
                clip_on=True
            )

        this_ax.set_ylabel(var.replace("\n", " "), fontsize=FONT_LABEL, color="black")
        this_ax.tick_params(axis="y", labelsize=10, colors="black")

        if i == 0:
            this_ax.spines["left"].set_color("black")
        else:
            this_ax.spines["right"].set_color("black")

    ax.set_xlim(0.45, len(variables) + 0.55)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(
        [v.replace("\n", "\n") for v in variables],
        fontsize=FONT_TICK,
        color="black"
    )

    ax.set_title(title, fontsize=FONT_TITLE, color="black")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.2, zorder=0)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.45)
    ax.tick_params(axis="x", labelsize=11, colors="black")

    if show_legend:
        handles = [
            Patch(facecolor=bin_colors[b], edgecolor="black",
                  linewidth=1.0, alpha=0.65, label=b)
            for b in bins
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=4,
            frameon=False,
            fontsize=FONT_LEGEND
        )


# violin
def plot_multi_axis_grouped_violin(ax, plot_data, title):
    variables = list(plot_data.keys())
    bins = ["B1", "B2", "B3", "B4"]

    x_centers = np.arange(1, len(variables) + 1)
    offsets = np.linspace(-0.24, 0.24, len(bins))

    axes = [ax]

    for i in range(1, len(variables)):
        ax_new = ax.twinx()
        ax_new.spines["right"].set_position(("axes", 1 + 0.075 * (i - 1)))
        ax_new.spines["right"].set_visible(True)
        axes.append(ax_new)

    for i, var in enumerate(variables):
        this_ax = axes[i]
        pos_center = x_centers[i]
        positions = pos_center + offsets
        values_list = plot_data[var]

        vp = this_ax.violinplot(values_list, positions=positions, widths=0.18)

        for part in ("cbars", "cmins", "cmaxes"):
            vp[part].set_color("#7F7F7F")
            vp[part].set_linewidth(1.0)

        for body, b in zip(vp["bodies"], bins):
            body.set_facecolor(bin_colors[b])
            body.set_edgecolor("black")
            body.set_alpha(0.6)

        means = [np.nanmean(v) if len(v) > 0 else np.nan for v in values_list]

        this_ax.scatter(
            positions, means, marker="^", s=45,
            color="black", edgecolor="black", linewidth=0.8, zorder=4
        )

        ymin, ymax = this_ax.get_ylim()
        text_offset = 0.035 * (ymax - ymin)

        for j, (x, m) in enumerate(zip(positions, means)):
            if np.isnan(m):
                continue
            label = f"{m:.3f}" if i <= 2 else f"{m:.1f}"

            if m >= 0:
                text_x = x + 0.015
                text_y = m + text_offset * 0.60
                ha_style = "left"
                va_style = "bottom"
            else:
                text_x = x - 0.015
                text_y = m - text_offset * 0.60
                ha_style = "right"
                va_style = "top"

            this_ax.text(
                text_x, text_y, label,
                ha=ha_style, va=va_style,
                fontsize=FONT_ANNOTATION,
                color="black",
                fontname="Times New Roman",
                zorder=5
            )

        all_vals = np.concatenate([
            v[np.isfinite(v)] for v in values_list if len(v) > 0
        ])

        if len(all_vals) > 0:
            max_abs = np.nanmax(np.abs(all_vals))
            if max_abs == 0:
                max_abs = 1e-6
            this_ax.set_ylim(-max_abs * 1.0, max_abs * 1.0)

        this_ax.set_ylabel(var.replace("\n", " "), fontsize=FONT_LABEL, color="black")
        this_ax.tick_params(axis="y", labelsize=10, colors="black")

        if i == 0:
            this_ax.spines["left"].set_color("black")
        else:
            this_ax.spines["right"].set_color("black")

    ax.set_xlim(0.45, len(variables) + 0.55)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(
        [v.replace("\n", "\n") for v in variables],
        fontsize=FONT_TICK,
        color="black"
    )

    ax.set_title(title, fontsize=FONT_TITLE, color="black")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.2)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.45)
    ax.tick_params(axis="x", labelsize=11, colors="black")

    handles = [
        Patch(facecolor=bin_colors[b], edgecolor="black",
              linewidth=1.0, alpha=0.65, label=b)
        for b in bins
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
        fontsize=FONT_LEGEND
    )


# Flood and non-flood half-violin plots
def set_half_violin_axis_limit(this_ax, all_vals, scale=1.2, percentile_clip=98):
    all_vals = all_vals[np.isfinite(all_vals)]
    if len(all_vals) == 0:
        return

    vmax = np.nanpercentile(np.abs(all_vals), percentile_clip)
    if vmax == 0:
        vmax = np.nanmax(np.abs(all_vals))
    if vmax == 0:
        vmax = 1e-6

    this_ax.set_ylim(-vmax * scale, vmax * scale)


def plot_multi_axis_half_violin(ax, plot_data, title):
    variables = list(plot_data.keys())
    x_centers = np.arange(1, len(variables) + 1)

    axes = [ax]

    for i in range(1, len(variables)):
        ax_new = ax.twinx()
        ax_new.spines["right"].set_position(("axes", 1 + 0.075 * (i - 1)))
        ax_new.spines["right"].set_visible(True)
        axes.append(ax_new)

    for i, var in enumerate(variables):
        this_ax = axes[i]
        pos = x_centers[i]

        flood_vals = plot_data[var]["flood"]
        nonflood_vals = plot_data[var]["nonflood"]

        flood_vals = flood_vals[np.isfinite(flood_vals)]
        nonflood_vals = nonflood_vals[np.isfinite(nonflood_vals)]

        vp_flood = this_ax.violinplot(
            [flood_vals], positions=[pos], widths=0.75,
            points=500, showmeans=False, showmedians=False, showextrema=False
        )

        for body in vp_flood["bodies"]:
            body.set_facecolor(season_colors["Flood season"])
            body.set_edgecolor("black")
            body.set_alpha(0.65)

            path = body.get_paths()[0]
            vertices = path.vertices
            vertices[:, 0] = np.minimum(vertices[:, 0], pos)

        vp_nonflood = this_ax.violinplot(
            [nonflood_vals], positions=[pos], widths=0.75,
            points=500, showmeans=False, showmedians=False, showextrema=False
        )

        for body in vp_nonflood["bodies"]:
            body.set_facecolor(season_colors["Non-flood season"])
            body.set_edgecolor("black")
            body.set_alpha(0.65)

            path = body.get_paths()[0]
            vertices = path.vertices
            vertices[:, 0] = np.maximum(vertices[:, 0], pos)

        all_vals = np.concatenate([flood_vals, nonflood_vals])
        set_half_violin_axis_limit(this_ax, all_vals, scale=1.2, percentile_clip=98)

        flood_mean = np.nanmean(flood_vals)
        nonflood_mean = np.nanmean(nonflood_vals)

        this_ax.scatter(pos - 0.12, flood_mean, marker="^", s=32, color="black", zorder=4)
        this_ax.scatter(pos + 0.12, nonflood_mean, marker="^", s=32, color="black", zorder=4)

        ymin, ymax = this_ax.get_ylim()
        text_offset = 0.04 * (ymax - ymin)

        if i <= 2:
            flood_label = f"{flood_mean:.3f}"
            nonflood_label = f"{nonflood_mean:.3f}"
        else:
            flood_label = f"{flood_mean:.1f}"
            nonflood_label = f"{nonflood_mean:.2f}"

        if flood_mean >= 0:
            flood_y = flood_mean + text_offset * 0.55
            flood_va = "bottom"
        else:
            flood_y = flood_mean - text_offset * 0.55
            flood_va = "top"

        this_ax.text(
            pos - 0.12, flood_y, flood_label,
            ha="center", va=flood_va,
            fontsize=FONT_ANNOTATION, color="black",
            fontname="Times New Roman", zorder=5
        )

        if nonflood_mean >= 0:
            nonflood_y = nonflood_mean + text_offset * 0.55
            nonflood_va = "bottom"
        else:
            nonflood_y = nonflood_mean - text_offset * 0.55
            nonflood_va = "top"

        this_ax.text(
            pos + 0.12, nonflood_y, nonflood_label,
            ha="center", va=nonflood_va,
            fontsize=FONT_ANNOTATION, color="black",
            fontname="Times New Roman", zorder=5
        )

        this_ax.set_ylabel(var.replace("\n", " "), fontsize=FONT_LABEL, color="black")
        this_ax.tick_params(axis="y", labelsize=10, colors="black")

        if i == 0:
            this_ax.spines["left"].set_color("black")
        else:
            this_ax.spines["right"].set_color("black")

    ax.set_xlim(0.4, len(variables) + 0.6)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(
        [v.replace("\n", "\n") for v in variables],
        fontsize=FONT_TICK,
        color="black"
    )

    ax.set_title(title, fontsize=FONT_TITLE, color="black")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.2)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.45)
    ax.tick_params(axis="x", labelsize=11, colors="black")

    handles = [
        Patch(facecolor=season_colors["Flood season"], edgecolor="black", label="Flood season"),
        Patch(facecolor=season_colors["Non-flood season"], edgecolor="black", label="Non-flood season"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND
    )


# Main workflow
# 1. Read drivers and rasterize the study area boundary.
first_driver = read_grid_csv(scenario_info[list(scenario_info.keys())[0]]["driver"])
inside_mask = build_inside_mask_from_csv_shape(first_driver.shape, bounds, shp_file)

print(f"Boundary pixels: {inside_mask.sum()} / {inside_mask.size} "
      f"({inside_mask.sum() / inside_mask.size * 100:.2f}%)")

bin_maps = {}
for scn, info in scenario_info.items():
    driver_arr = read_grid_csv(info["driver"])
    bin_maps[scn] = make_equal_quartile_bins(driver_arr, inside_mask=inside_mask)

print("B1-B4 bins created inside the study area.")

# 2. Scenario differences
for season in seasons:
    for metric_name, metric_folder in metrics.items():
        metric_in_dir = os.path.join(in_root, season, metric_folder)

        s1 = read_grid_csv(os.path.join(metric_in_dir, "S1.csv"))
        s2 = read_grid_csv(os.path.join(metric_in_dir, "S2.csv"))
        s3 = read_grid_csv(os.path.join(metric_in_dir, "S3.csv"))

        save_grid_csv(s1 - s2, os.path.join(diff_root, season, metric_folder, "S1-S2.csv"))
        save_grid_csv(s3 - s1, os.path.join(diff_root, season, metric_folder, "S3-S1.csv"))

print("Scenario difference files saved.")

# 3. Bin statistics
for scn, info in scenario_info.items():
    diff_file = info["diff_file"]
    bin_arr = bin_maps[scn]

    for season in seasons:
        season_result_dir = os.path.join(result_root, scn, season)
        os.makedirs(season_result_dir, exist_ok=True)

        for metric_name, metric_folder in metrics.items():
            data_path = os.path.join(diff_root, season, metric_folder, diff_file)
            data_arr = read_grid_csv_inside(data_path, inside_mask)

            stat_df = calc_stats_by_bins(data_arr, bin_arr)
            stat_df.to_csv(os.path.join(season_result_dir, f"{metric_folder}.csv"))

print("B1-B4 statistics saved for the study area.")

# CSV summaries
csv_output_dir = os.path.join(fig_root, "csv_summary")
os.makedirs(csv_output_dir, exist_ok=True)

# 1. annual
for scn, info in scenario_info.items():
    diff_file = info["diff_file"]
    bin_arr = bin_maps[scn]
    out_df = []

    for metric_name, metric_folder in metrics.items():
        data_path = os.path.join(diff_root, "annual", metric_folder, diff_file)
        data_arr = read_grid_csv_inside(data_path, inside_mask)

        stat_df = calc_violin_summary_by_bins(data_arr, bin_arr)
        stat_df.insert(0, "Statistic", stat_df.index)
        stat_df.insert(0, "Metric", metric_name.replace("\n", " "))
        out_df.append(stat_df.reset_index(drop=True))

    out_df = pd.concat(out_df, ignore_index=True)
    out_path = os.path.join(csv_output_dir, f"{scn}_annual_mechanism_B1_B4_violin_summary.csv")
    out_df.to_csv(out_path, index=False)
    print("Saved:", out_path)

# 2. flood / nonflood
for season in ["flood", "nonflood"]:
    for scn, info in scenario_info.items():
        diff_file = info["diff_file"]
        bin_arr = bin_maps[scn]
        out_df = []

        for metric_name, metric_folder in metrics.items():
            data_path = os.path.join(diff_root, season, metric_folder, diff_file)
            data_arr = read_grid_csv_inside(data_path, inside_mask)

            stat_df = calc_violin_summary_by_bins(data_arr, bin_arr)
            stat_df.insert(0, "Statistic", stat_df.index)
            stat_df.insert(0, "Metric", metric_name.replace("\n", " "))
            out_df.append(stat_df.reset_index(drop=True))

        out_df = pd.concat(out_df, ignore_index=True)
        out_path = os.path.join(csv_output_dir, f"{scn}_{season}_mechanism_B1_B4_violin_summary.csv")
        out_df.to_csv(out_path, index=False)
        print("Saved:", out_path)

# 3. half violin mean
for scn, info in scenario_info.items():
    diff_file = info["diff_file"]
    out_df = []

    for metric_name, metric_folder in metrics.items():
        flood_path = os.path.join(diff_root, "flood", metric_folder, diff_file)
        nonflood_path = os.path.join(diff_root, "nonflood", metric_folder, diff_file)

        flood_arr = read_grid_csv_inside(flood_path, inside_mask)
        nonflood_arr = read_grid_csv_inside(nonflood_path, inside_mask)

        flood_vals = flood_arr[np.isfinite(flood_arr)]
        nonflood_vals = nonflood_arr[np.isfinite(nonflood_arr)]

        stat_df = calc_half_violin_mean(flood_vals, nonflood_vals)
        stat_df.insert(0, "Season", stat_df.index)
        stat_df.insert(0, "Metric", metric_name.replace("\n", " "))
        out_df.append(stat_df.reset_index(drop=True))

    out_df = pd.concat(out_df, ignore_index=True)
    out_path = os.path.join(csv_output_dir, f"{scn}_flood_nonflood_half_violin_mean.csv")
    out_df.to_csv(out_path, index=False)
    print("Saved:", out_path)

# Boxplots and violin plots
os.makedirs(fig_root, exist_ok=True)

for season in seasons:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=600)
    fig_v, axes_v = plt.subplots(2, 1, figsize=(14, 8), dpi=600)

    for ax, ax_v, scn in zip(axes, axes_v, scenario_info.keys()):
        plot_data = get_box_data_for_plot(scn, season)
        is_a_panel = (scn == list(scenario_info.keys())[0])

        plot_multi_axis_grouped_box(
            ax, plot_data, scenario_info[scn]["title"],
            show_legend=not is_a_panel,
            y_expand=3.0 if is_a_panel else 1.0
        )
        plot_multi_axis_grouped_violin(ax_v, plot_data, scenario_info[scn]["title"])

    fig.tight_layout()
    fig_v.tight_layout()

    fig_path = os.path.join(fig_root, f"{season}_mechanism_B1_B4_boxplot.png")
    fig.savefig(fig_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig_path_v = os.path.join(fig_root, f"{season}_mechanism_B1_B4_violin.png")
    fig_v.savefig(fig_path_v, dpi=600, bbox_inches="tight")
    plt.close(fig_v)

    print("Saved:", fig_path)
    print("Saved:", fig_path_v)

# Flood vs. non-flood half-violin plots
fig_hv, axes_hv = plt.subplots(2, 1, figsize=(14, 8), dpi=600)

for i, (ax, scn) in enumerate(zip(axes_hv, scenario_info.keys())):
    season_compare_data = get_season_compare_data_for_plot(scn)
    plot_multi_axis_half_violin(ax, season_compare_data, scenario_info[scn]["title"])

    if i == 0:
        for a in ax.figure.axes:
            ymin, ymax = a.get_ylim()
            a.set_ylim(ymin * 0.5, ymax * 0.5)

fig_hv.tight_layout()
half_violin_path = os.path.join(fig_root, "flood_nonflood_half_violin.png")
fig_hv.savefig(half_violin_path, dpi=600, bbox_inches="tight")
plt.close(fig_hv)

print("Saved:", half_violin_path)
print("All tasks completed.")