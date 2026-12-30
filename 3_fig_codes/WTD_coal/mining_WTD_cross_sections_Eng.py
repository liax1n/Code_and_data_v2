import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Arial'

# File paths

in_dir = r"./3_WTD_csv"
fig_out_dir = r"./4_point2_add_dem4"
point_out_dir = r"./4_point2_add_dem4/5_WTD_point_csv_add_dem"

os.makedirs(point_out_dir, exist_ok=True)
os.makedirs(fig_out_dir, exist_ok=True)

s1_csv = os.path.join(in_dir, "S1.csv")
s4_csv = os.path.join(in_dir, "S4.csv")
diff_csv = os.path.join(in_dir, "S4-S1.csv")

# DEM / basemap
dem_csv = os.path.join(in_dir, "basemap_new1.csv")

# Center grid coordinates

points = [
    ("EX", 126),
    ("FZ", 148),
    ("GK", 114),
    ("HA", 118),
    ("HO", 97),
    ("HM", 147),
    ("HN", 155),
    ("IP", 16),
    ("IM", 94),
    ("IZ", 65),
    ("KB", 67),
    ("KO", 37),
    ("KV", 37),
    ("KU", 26),
    ("LL", 36)
]

# Maximum ring distance (km)
max_distance = 10

# Elevation axis

INVERT_Y_AXIS = False

# Grid index conversion

def excel_col_to_index(col):
    """
    Convert an Excel column label to a zero-based index.
    """

    if isinstance(col, int):
        return col - 1

    col = col.upper().strip()
    num = 0

    for char in col:
        if not ("A" <= char <= "Z"):
            raise ValueError(f"Invalid Excel column: {col}")
        num = num * 26 + (ord(char) - ord("A") + 1)

    return num - 1


def excel_row_to_index(row):
    """
    Convert an Excel row number to a zero-based index.
    """
    return int(row) - 1

# Load spatial data

def read_spatial_csv(csv_path):
    arr = pd.read_csv(csv_path, header=None).values.astype("float64")
    return arr


S1_WTD = read_spatial_csv(s1_csv)
S4_WTD = read_spatial_csv(s4_csv)
DIFF_WTD = read_spatial_csv(diff_csv)
DEM = read_spatial_csv(dem_csv)

# Groundwater elevation = DEM - WTD
S1_WL = DEM - S1_WTD
S4_WL = DEM - S4_WTD

# Groundwater elevation difference:
# S4_WL - S1_WL = (DEM - S4_WTD) - (DEM - S1_WTD)
#               = S1_WTD - S4_WTD
DIFF_WL = S4_WL - S1_WL

data_dict = {
    "S1": {
        "wtd": S1_WTD,
        "dem": DEM,
        "water_level": S1_WL
    },
    "S4": {
        "wtd": S4_WTD,
        "dem": DEM,
        "water_level": S4_WL
    },
    "S4-S1": {
        "wtd": DIFF_WTD,
        "dem": DEM,
        "water_level": DIFF_WL
    }
}

# Extract grid-ring averages

def safe_mean(arr, cells):
    """
    Average finite values in valid grid cells.
    """

    nrow, ncol = arr.shape
    values = []

    for r, c in cells:
        if 0 <= r < nrow and 0 <= c < ncol:
            value = arr[r, c]
            if np.isfinite(value):
                values.append(value)

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def get_left_right_cells(row, col, distance, side):
    """
    Return cells on the left or right half of a square grid ring.
    Each ring extends one grid cell (1 km) farther from the center.
    """

    d = distance
    cells = []

    if side == "left":
        # Left edge
        for rr in range(row - d, row + d + 1):
            cells.append((rr, col - d))

        # Upper edge
        for cc in range(col - d + 1, col + 1):
            cells.append((row - d, cc))

        # Lower edge
        for cc in range(col - d + 1, col + 1):
            cells.append((row + d, cc))

    elif side == "right":
        # Right edge
        for rr in range(row - d, row + d + 1):
            cells.append((rr, col + d))

        # Upper edge
        for cc in range(col, col + d):
            cells.append((row - d, cc))

        # Lower edge
        for cc in range(col, col + d):
            cells.append((row + d, cc))

    else:
        raise ValueError("side must be 'left' or 'right'")

    # Remove duplicates
    cells = list(dict.fromkeys(cells))

    return cells


def extract_point_profile(arr, row, col, max_distance=10):
    """
    Extract left and right ring means around a center cell.

    Columns:
        distance, left, right, center
    """

    records = []

    center_value = safe_mean(arr, [(row, col)])

    records.append({
        "distance": 0,
        "left": np.nan,
        "right": np.nan,
        "center": center_value
    })

    for d in range(1, max_distance + 1):
        left_cells = get_left_right_cells(row, col, d, side="left")
        right_cells = get_left_right_cells(row, col, d, side="right")

        left_mean = safe_mean(arr, left_cells)
        right_mean = safe_mean(arr, right_cells)

        records.append({
            "distance": d,
            "left": left_mean,
            "right": right_mean,
            "center": np.nan
        })

    return pd.DataFrame(records)


def merge_wtd_dem_waterlevel_profiles(wtd_profile, dem_profile, wl_profile):
    """
    Merge WTD, DEM, and water-level profiles.

    Columns:
        distance
        wtd_left, wtd_right, wtd_center
        dem_left, dem_right, dem_center
        water_level_left, water_level_right, water_level_center
    """

    out_df = pd.DataFrame()
    out_df["distance"] = wtd_profile["distance"]

    out_df["wtd_left"] = wtd_profile["left"]
    out_df["wtd_right"] = wtd_profile["right"]
    out_df["wtd_center"] = wtd_profile["center"]

    out_df["dem_left"] = dem_profile["left"]
    out_df["dem_right"] = dem_profile["right"]
    out_df["dem_center"] = dem_profile["center"]

    out_df["water_level_left"] = wl_profile["left"]
    out_df["water_level_right"] = wl_profile["right"]
    out_df["water_level_center"] = wl_profile["center"]

    return out_df

# Export point profiles

all_profiles = {}

# Store point coordinates and indices
point_info_records = []

for point_id, (excel_col, excel_row) in enumerate(points, start=1):
    row = excel_row_to_index(excel_row)
    col = excel_col_to_index(excel_col)

    print(f"Processing point{point_id}: Excel coordinates=({excel_col}, {excel_row}), Python indices=(row={row}, col={col})")

    point_info_records.append({
        "point_id": f"point{point_id}",
        "point_number": point_id,
        "excel_col": excel_col,
        "excel_row": excel_row,
        "python_row": row,
        "python_col": col
    })

    all_profiles[point_id] = {}

    for scenario_name, arrs in data_dict.items():

        wtd_profile = extract_point_profile(
            arr=arrs["wtd"],
            row=row,
            col=col,
            max_distance=max_distance
        )

        dem_profile = extract_point_profile(
            arr=arrs["dem"],
            row=row,
            col=col,
            max_distance=max_distance
        )

        wl_profile = extract_point_profile(
            arr=arrs["water_level"],
            row=row,
            col=col,
            max_distance=max_distance
        )

        profile_df = merge_wtd_dem_waterlevel_profiles(
            wtd_profile=wtd_profile,
            dem_profile=dem_profile,
            wl_profile=wl_profile
        )

        out_name = f"point{point_id}_{scenario_name}.csv"
        out_path = os.path.join(point_out_dir, out_name)

        profile_df.to_csv(
            out_path,
            index=False,
            float_format="%.5f"
        )

        all_profiles[point_id][scenario_name] = profile_df

        print(f"Saved: {out_path}")

# Export point coordinates

point_info_df = pd.DataFrame(point_info_records)

point_info_csv = os.path.join(point_out_dir, "point_coordinate_info.csv")

point_info_df.to_csv(
    point_info_csv,
    index=False,
    encoding="utf-8-sig"
)

print(f"Point coordinates saved: {point_info_csv}")

# Plot individual cross-sections

from scipy.interpolate import make_interp_spline
from matplotlib.ticker import FormatStrFormatter


def profile_column_to_xy(profile_df, left_col, right_col, center_col):
    """
    Convert left, right, and center columns to x-y coordinates.

    distance=0 -> x=0
    left d     -> x=-d
    right d    -> x= d
    """

    x_values = []
    y_values = []

    # Left: -10, -9, ..., -1
    left_df = profile_df[profile_df["distance"] > 0].copy()
    left_df = left_df.sort_values("distance", ascending=False)

    for _, row in left_df.iterrows():
        d = int(row["distance"])
        x_values.append(-d)
        y_values.append(row[left_col])

    # Center: 0
    center_value = profile_df.loc[profile_df["distance"] == 0, center_col].values[0]
    x_values.append(0)
    y_values.append(center_value)

    # Right: 1, 2, ..., 10
    right_df = profile_df[profile_df["distance"] > 0].copy()
    right_df = right_df.sort_values("distance", ascending=True)

    for _, row in right_df.iterrows():
        d = int(row["distance"])
        x_values.append(d)
        y_values.append(row[right_col])

    return np.array(x_values), np.array(y_values)


def smooth_line(x, y, n_points=300):
    """
    Smooth curves for plotting using cubic splines.
    Return the original samples when fewer than four are valid.
    """

    mask = np.isfinite(x) & np.isfinite(y)
    x_valid = x[mask]
    y_valid = y[mask]

    if len(x_valid) < 4:
        return x_valid, y_valid

    sort_idx = np.argsort(x_valid)
    x_valid = x_valid[sort_idx]
    y_valid = y_valid[sort_idx]

    x_smooth = np.linspace(x_valid.min(), x_valid.max(), n_points)
    spline = make_interp_spline(x_valid, y_valid, k=3)
    y_smooth = spline(x_smooth)

    return x_smooth, y_smooth

# Plot style

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"


for point_id in all_profiles.keys():

    s1_profile = all_profiles[point_id]["S1"]
    s4_profile = all_profiles[point_id]["S4"]

    # DEM profile
    x_dem, y_dem = profile_column_to_xy(
        s1_profile,
        left_col="dem_left",
        right_col="dem_right",
        center_col="dem_center"
    )

    # S1 groundwater elevation
    x_s1, y_s1_wl = profile_column_to_xy(
        s1_profile,
        left_col="water_level_left",
        right_col="water_level_right",
        center_col="water_level_center"
    )

    # S4 groundwater elevation
    x_s4, y_s4_wl = profile_column_to_xy(
        s4_profile,
        left_col="water_level_left",
        right_col="water_level_right",
        center_col="water_level_center"
    )

    # Smooth curves
    x_dem_smooth, y_dem_smooth = smooth_line(x_dem, y_dem)
    x_s1_smooth, y_s1_smooth = smooth_line(x_s1, y_s1_wl)
    x_s4_smooth, y_s4_smooth = smooth_line(x_s4, y_s4_wl)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    # -----------------------------------------------------
    # DEM: solid black line
    # -----------------------------------------------------
    ax.plot(
        x_dem_smooth, y_dem_smooth,
        linestyle="-",
        linewidth=2,
        color="black",
        label="DEM",
        zorder=5
    )

    # -----------------------------------------------------
    # S1 baseline: dashed gray line
    # -----------------------------------------------------
    ax.plot(
        x_s1_smooth, y_s1_smooth,
        linestyle="--",
        linewidth=1.5,
        color="#7A7A7A",
        label="S1 baseline",
        zorder=3
    )

    # -----------------------------------------------------
    # S4 mining: solid red line
    # -----------------------------------------------------
    ax.plot(
        x_s4_smooth, y_s4_smooth,
        linestyle="-",
        linewidth=1.5,
        color="#B22222",
        label="S4 mining",
        zorder=4
    )

    # -----------------------------------------------------
    # Center grid cell
    # -----------------------------------------------------
    ax.axvline(
        0,
        linewidth=1.0,
        linestyle=":",
        color="0.65",
        zorder=1
    )

    # -----------------------------------------------------
    # X-axis settings
    # -----------------------------------------------------
    ax.set_xlim(-6, 6)

    # Use absolute distance labels
    ax.set_xticks([-5, 0, 5])
    ax.set_xticklabels(["5", "0", "5"], fontsize=12)

    ax.set_xlabel(
        "Distance from point (km)",
        fontsize=14,
        labelpad=8
    )

    # Hide x-axis tick marks
    ax.tick_params(
        axis="x",
        which="both",
        length=0,
        labelsize=14
    )

    # Label left and right directions
    ax.text(
        -6,
        -0.08,
        "West",
        transform=ax.get_xaxis_transform(),
        fontsize=15,
        ha="center",
        va="top"
    )

    ax.text(
        6,
        -0.08,
        "East",
        transform=ax.get_xaxis_transform(),
        fontsize=15,
        ha="center",
        va="top"
    )

    # -----------------------------------------------------
    # Elevation axis settings
    # -----------------------------------------------------
    ax.set_ylabel("")

    # Keep elevation increasing upward
    if INVERT_Y_AXIS:
        ax.invert_yaxis()

    # Set elevation limits
    # Use data within ±6 km
    x_limit_for_ylim = 6

    mask_dem = np.isfinite(y_dem) & (x_dem >= -x_limit_for_ylim) & (x_dem <= x_limit_for_ylim)
    mask_s1 = np.isfinite(y_s1_wl) & (x_s1 >= -x_limit_for_ylim) & (x_s1 <= x_limit_for_ylim)
    mask_s4 = np.isfinite(y_s4_wl) & (x_s4 >= -x_limit_for_ylim) & (x_s4 <= x_limit_for_ylim)

    all_y = np.concatenate([
        y_dem[mask_dem],
        y_s1_wl[mask_s1],
        y_s4_wl[mask_s4]
    ])

    y_min = np.nanmin(all_y)
    y_max = np.nanmax(all_y)

    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1

    # Reduce vertical padding for points 1, 3, and 4
    if point_id in [1, 3, 4]:
        y_pad_ratio = 0.02
    else:
        y_pad_ratio = 0.08

    ax.set_ylim(
        y_min - y_pad_ratio * y_range,
        y_max + y_pad_ratio * y_range
    )

    y_min = np.nanmin(all_y)
    y_max = np.nanmax(all_y)

    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1

    ax.set_ylim(
        y_min - 0.08 * y_range,
        y_max + 0.08 * y_range
    )

    # Use integer elevation labels
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    # -----------------------------------------------------
    # Draw an upward y-axis arrow

    # -----------------------------------------------------
    ax.spines["left"].set_visible(False)

    for side in ["top", "right", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.0)
        ax.spines[side].set_color("black")

    ax.annotate(
        "",
        xy=(0.0, 1.04),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.2,
            color="black",
            mutation_scale=13,
            shrinkA=0,
            shrinkB=0
        ),
        annotation_clip=False,
        zorder=5
    )

    ax.yaxis.set_ticks_position("left")
    ax.yaxis.set_label_position("left")

    ax.tick_params(
        axis="y",
        which="both",
        direction="out",
        length=3.5,
        width=0.9,
        labelsize=12
    )

    # Horizontal y-axis label
    ax.text(
        -0.03,
        1.08,
        "Elevation (m)",
        transform=ax.transAxes,
        fontsize=14,
        ha="center",
        va="bottom",
        rotation=0
    )

    # -----------------------------------------------------
    # Grid, title, and legend
    # -----------------------------------------------------
    ax.grid(
        True,
        which="major",
        linestyle="-",
        linewidth=0.4,
        alpha=0.20
    )

    ax.set_title(
        f"Point {point_id}",
        fontsize=15,
        pad=10
    )

    ax.legend(
        frameon=False,
        fontsize=12,
        loc="best",
        handlelength=2.8
    )

    plt.tight_layout()

    fig_path = os.path.join(fig_out_dir, f"point{point_id}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Cross-section saved: {fig_path}")

# Combine six selected cross-sections
#    Arrange existing images in two rows of three

import matplotlib.image as mpimg

selected_points = [1, 3, 4, 5, 7, 11]

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 8.2)
)

axes = axes.flatten()

for ax, point_id in zip(axes, selected_points):
    img_path = os.path.join(fig_out_dir, f"point{point_id}.png")

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Individual figure not found: {img_path}")

    img = mpimg.imread(img_path)

    ax.imshow(img)
    ax.axis("off")

# Hide unused panels
for ax in axes[len(selected_points):]:
    ax.axis("off")

plt.subplots_adjust(
    left=0.12,
    right=0.88,
    bottom=0.02,
    top=0.68,
    wspace=0.02,
    hspace=0.00
)

composite_png = os.path.join(fig_out_dir, "selected_points_1_3_4_5_7_11_composite.png")
composite_pdf = os.path.join(fig_out_dir, "selected_points_1_3_4_5_7_11_composite.pdf")

plt.savefig(composite_png, dpi=900, bbox_inches="tight", pad_inches=0.02)
plt.savefig(composite_pdf, dpi=900, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

print(f"Composite PNG saved: {composite_png}")
print(f"Composite PDF saved: {composite_pdf}")

print("All processing completed.")
