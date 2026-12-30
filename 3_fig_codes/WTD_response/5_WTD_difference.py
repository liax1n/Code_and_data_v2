from pathlib import Path

import numpy as np
import geopandas as gpd
from rasterio.transform import from_bounds
from rasterio.features import rasterize
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle


# File paths
NPY_DIR = Path("../../2_codes_and_outputs/1_WTD_daily")
SHP_FILE = Path("../ET_validation/boundary/MUUS.shp")

OUT_PNG = Path("./WTD_difference.png")
# Parameters
lon_min, lon_max = 107.3, 110.6
lat_min, lat_max = 37.4, 39.4
MAP_VMIN, MAP_VMAX = -0.5, 0.5
LOW_Q, HIGH_Q, MINE_HIGH_Q = 10, 90, 99
BIN_EDGES = [-np.inf, -0.2, -0.1, 0, 0.1, 0.2, np.inf]
BIN_COLORS = ["#8B0000", "#D7301F", "#FCAE91", "#C6DBEF", "#4292C6", "#08306B"]
LABELS = ["S1-S2", "S3-S1", "S4-S1"]
TITLE_SIZE, TICK_SIZE, LABEL_SIZE = 16, 14, 15

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.unicode_minus": False
})


# Load WTD and boundary
def load_data():
    means = []
    expected_shape = None

    for i in range(1, 5):
        path = NPY_DIR / f"S{i}_WTD_daily.npy"
        data = np.load(path, mmap_mode="r")

        if data.ndim != 3 or data.shape[0] == 0:
            raise ValueError(f"{path.name}: expected a nonempty (time, y, x) array.")

        if expected_shape is None:
            expected_shape = data.shape
        elif data.shape != expected_shape:
            raise ValueError(f"{path.name}: shape differs from S1.")

        means.append(np.nanmean(data, axis=0))

    print(f"Data shape: {expected_shape}")

    if not SHP_FILE.is_file():
        raise FileNotFoundError(f"MUUS boundary not found: {SHP_FILE}")

    boundary = gpd.read_file(SHP_FILE)

    if boundary.crs is None:
        raise ValueError("MUUS boundary CRS is missing. Define its true CRS first.")

    boundary = boundary.to_crs("EPSG:4326")
    boundary = boundary[boundary.geometry.notna() & ~boundary.geometry.is_empty]

    if boundary.empty:
        raise ValueError("MUUS boundary has no geometries.")

    shape = means[0].shape
    ny, nx = shape
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, nx, ny)

    inside = rasterize(
        [(geom, 1) for geom in boundary.geometry],
        out_shape=shape, transform=transform,
        fill=0, all_touched=False, dtype=np.uint8
    ).astype(bool)

    valid = inside & np.logical_and.reduce([np.isfinite(a) for a in means])

    if not valid.any():
        raise ValueError("No common valid pixels inside MUUS.")

    s1, s2, s3, s4 = means
    deltas = [s1 - s2, s3 - s1, s4 - s1]
    deltas = [np.where(valid, arr, np.nan) for arr in deltas]

    print(f"Boundary pixels: {inside.sum()} / {inside.size}")
    print(f"Common valid pixels: {valid.sum()}")

    return deltas, boundary, valid


# Spatial maps


def format_geo_ax(ax, show_ylabels=True):
    xticks = [108, 109, 110]
    yticks = [38, 39]

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x)}°E"))
    if show_ylabels:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{int(y)}°N"))
    else:
        ax.set_yticklabels([])

    ax.tick_params(axis="both", labelsize=TICK_SIZE, length=4, width=1.0, direction="out")

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

def plot_map(ax, delta_wtd, gdf=None, title=""):
    cmap = plt.cm.RdBu
    norm = TwoSlopeNorm(vmin=MAP_VMIN, vcenter=0.0, vmax=MAP_VMAX)

    im = ax.imshow(
        delta_wtd,
        cmap=cmap,
        norm=norm,
        origin="upper",
        extent=[lon_min, lon_max, lat_min, lat_max],
        interpolation="nearest",
        aspect="auto",
    )

    if gdf is not None:
        gdf.plot(ax=ax, edgecolor="black", linewidth=1.0, facecolor="none")

    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold", pad=6)
    return im

# Cumulative distribution

def plot_cdf_panel(ax, delta_list, labels, colors):
    for arr, lab, col in zip(delta_list, labels, colors):
        data = np.sort(arr[np.isfinite(arr)])
        y = np.linspace(0, 1, len(data), endpoint=True)

        ax.plot(data, y, color=col, lw=2.4, linestyle="--", label=lab)

        q10 = np.percentile(data, 10)
        q90 = np.percentile(data, 90)

        y10 = np.searchsorted(data, q10) / max(len(data) - 1, 1)
        y90 = np.searchsorted(data, q90) / max(len(data) - 1, 1)

        ax.plot(q10, y10, marker="s", color=col, ms=6)
        ax.plot(q90, y90, marker="s", color=col, ms=6)

    ax.set_xlim(-0.20, 0.20)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax.set_xticklabels(["-0.2", "-0.1", "0", "0.1", "0.2"], fontsize=TICK_SIZE)

    ax.set_xlabel("Difference from S1 (m)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Cumulative probability", fontsize=LABEL_SIZE)
    ax.set_title("(d) CDF of differences", fontsize=TITLE_SIZE, fontweight="bold", pad=6)

    ax.axvline(0, color="black", linewidth=1.6)
    ax.axhline(0.10, color="gray", linewidth=1.2, linestyle="--")
    ax.axhline(0.90, color="gray", linewidth=1.2, linestyle="--")

    ax.text(0.195, 0.10 - 0.02, "P10",
            ha="right", va="top",
            fontsize=12.5, fontweight="bold", color="gray")
    ax.text(0.195, 0.90 - 0.02, "P90",
            ha="right", va="top",
            fontsize=12.5, fontweight="bold", color="gray")

    ax.grid(False)

    leg = ax.legend(
        loc="upper left",
        fontsize=13,
        frameon=True,
        handlelength=3.0,
        borderpad=0.9,
        labelspacing=0.7,
        handletextpad=0.8,
    )
    leg.get_frame().set_linewidth(1.0)
    leg.get_frame().set_alpha(1.0)

    ax.tick_params(axis="both", labelsize=TICK_SIZE)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

# Discrete color scale
def add_color_scale_right_bottom(ax):
    ax.set_axis_off()
    x, width = 0.18, 0.42
    height = 1 / len(BIN_COLORS)

    for i, color in enumerate(reversed(BIN_COLORS)):
        ax.add_patch(Rectangle(
            (x, i * height), width, height,
            transform=ax.transAxes, facecolor=color, edgecolor="white", linewidth=0.8
        ))

    ax.add_patch(Rectangle(
        (x, 0), width, 1, transform=ax.transAxes,
        facecolor="none", edgecolor="black", linewidth=0.9
    ))

    for k, value in enumerate([0.2, 0.1, 0, -0.1, -0.2], 1):
        ax.text(x + width + 0.10, 1 - k * height, f"{value:.1f}",
                transform=ax.transAxes, ha="left", va="center", fontsize=12)

    ax.text(x + width + 0.90, 0.5, "WTD difference (m)",
            transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=12.5)


# Spatial proportions
def bin_percentages(arr, valid):
    counts, _ = np.histogram(arr[valid & np.isfinite(arr)], bins=BIN_EDGES)
    return counts / counts.sum() * 100 if counts.sum() else np.zeros(len(BIN_COLORS))


def plot_stacked_bar_panel(ax, delta_list, labels, valid_mask):
    percentages = np.array([bin_percentages(a, valid_mask) for a in delta_list])
    x = np.arange(len(labels))
    bottoms = np.zeros(len(labels))

    for i, color in enumerate(BIN_COLORS):
        vals = percentages[:, i]
        ax.bar(x, vals, width=0.78, bottom=bottoms,
               color=color, edgecolor="white", linewidth=0.9)
        bottoms += vals

    for j, pct in enumerate(percentages):
        centers = np.r_[0, np.cumsum(pct[:-1])] + pct / 2

        # Combine the two outer classes on each side for mining.
        if j == 2:
            for i in (2, 3):
                ax.text(j, centers[i], f"{pct[i]:.1f}%", ha="center", va="center",
                        fontsize=11.5, fontweight="bold")
            top_sum, bottom_sum = pct[4:6].sum(), pct[:2].sum()
            for anchor, ypos, value in [(100, 96.5, top_sum), (bottom_sum, 4, bottom_sum)]:
                ax.plot([j, j + 0.19], [anchor, ypos], color="black", lw=0.9)
                ax.text(j + 0.22, ypos, f"{value:.1f}%", ha="left", va="center",
                        fontsize=11.5, fontweight="bold")
            continue

        for i, (value, center) in enumerate(zip(pct, centers)):
            if value == 0:
                continue
            threshold = 6 if j == 0 else 3
            if value >= threshold or (j == 0 and i in (4, 5)):
                color = "white" if i in (0, 1, 4, 5) else "black"
                ax.text(j, center, f"{value:.1f}%", ha="center", va="center",
                        fontsize=11.5, color=color, fontweight="bold")
            else:
                offset = 2 if center < 10 else 0
                if j == 1 and i in (4, 5):
                    offset = 1.8
                ax.plot([j, j + 0.18], [center, center + offset], color="black", lw=0.8)
                ax.text(j + 0.20, center + offset, f"{value:.1f}%", ha="left",
                        va="center", fontsize=10.5, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{i}%" for i in range(0, 101, 20)], fontsize=TICK_SIZE)
    ax.set_ylabel("Percentage of grid cells", fontsize=LABEL_SIZE)
    ax.set_title("(f) Spatial proportion across ΔWTD classes",
                 fontsize=TITLE_SIZE, fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


# Tail-intensity boxplots

def plot_tail_boxplot_panel(ax, delta_list, labels, valid_mask):
    all_box_data = []

    for i, arr in enumerate(delta_list):
        values = arr[valid_mask & np.isfinite(arr)]
        if values.size:
            q_low, q_high = np.percentile(values, [LOW_Q, MINE_HIGH_Q if i == 2 else HIGH_Q])
            all_box_data.extend([values[values <= q_low], values[values >= q_high]])
        else:
            all_box_data.extend([np.array([]), np.array([])])

    valid_groups = [d for d in all_box_data if len(d) > 0]
    if len(valid_groups) == 0:
        ax.text(0.5, 0.5, "No valid tail data", transform=ax.transAxes,
                ha="center", va="center", fontsize=13)
        return

    all_values = np.concatenate(valid_groups)
    y_min = np.nanpercentile(all_values, 2) - 0.02
    y_max = np.nanpercentile(all_values, 98) + 0.02

    y_range = y_max - y_min
    y_max_plot = y_max + 0.05 * y_range

    ax.set_xlim(0.3, 5.5)
    ax.set_ylim(y_min, y_max_plot)

    positions = [0.8, 1.4, 2.6, 3.2, 4.4, 5.0]

    bp = ax.boxplot(
        all_box_data,
        positions=positions,
        patch_artist=True,
        widths=0.35,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="black", linewidth=1.0),
        capprops=dict(color="black", linewidth=1.0),
        boxprops=dict(edgecolor="black", linewidth=1.0),
    )

    box_colors = ["#D7301F", "#3182BD"] * 3
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    for p, data in zip(positions, all_box_data):
        if len(data) == 0:
            continue

        med = np.median(data)

        if med < 0:
            offset = 0.23
            y_shift = 0.00
        else:
            offset = 0.19
            y_shift = 0.00

        ax.text(
            p + offset,
            med + y_shift,
            f"{med:.2f}",
            fontsize=12,
            fontweight="bold",
            ha="left",
            va="center"
        )

    ax.axvline(2.0, color="black", linewidth=1.0)
    ax.axvline(3.8, color="black", linewidth=1.0)

    group_lefts = [0.7, 2.6, 4.4]
    y_text = y_max_plot - 0.04 * (y_max_plot - y_min)

    for x_left, lab in zip(group_lefts, labels):
        ax.text(
            x_left, y_text, lab,
            fontsize=13, fontweight="bold",
            ha="left", va="top"
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)

    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["≤P10", "≥P90", "≤P10", "≥P90", "≤P10", "≥P99"],
        fontsize=11.5
    )

    ax.set_ylabel("ΔWTD (m)", fontsize=LABEL_SIZE)
    ax.set_title("(e) Tail-intensity boxplots",
                 fontsize=TITLE_SIZE, fontweight="bold", pad=6)

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

# Main workflow
def main():
    deltas, boundary, valid = load_data()
    fig = plt.figure(figsize=(18.0, 10.2))

    # Top row: maps
    map_positions = [[x, 0.57, 0.27, 0.34] for x in (0.05, 0.35, 0.65)]
    for pos, arr, label, letter in zip(map_positions, deltas, LABELS, "abc"):
        ax = fig.add_axes(pos)
        im = plot_map(ax, arr, boundary, f"({letter}) WTD difference ({label})")
        format_geo_ax(ax)

    cax = fig.add_axes([0.94, 0.57, 0.012, 0.34])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("WTD difference (m)", fontsize=LABEL_SIZE)
    cb.ax.tick_params(labelsize=TICK_SIZE)

    # Bottom row: CDF, tail intensity, and spatial proportions
    ax_d = fig.add_axes([0.05, 0.17, 0.26, 0.34])
    ax_e = fig.add_axes([0.37, 0.17, 0.25, 0.34])
    ax_f = fig.add_axes([0.68, 0.17, 0.24, 0.34])
    legend_ax = fig.add_axes([0.935, 0.17, 0.028, 0.34])

    plot_cdf_panel(ax_d, deltas, ["S1 - S2", "S3 - S1", "S4 - S1"], ["green", "red", "blue"])
    plot_tail_boxplot_panel(ax_e, deltas, LABELS, valid)
    plot_stacked_bar_panel(ax_f, deltas, LABELS, valid)
    add_color_scale_right_bottom(legend_ax)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
