# -*- coding: utf-8 -*-
"""
Composite figure for mining-induced ΔWTD hotspot interpretation

Figure layout:
(a) Large mining-induced ΔWTD Gi* hotspot map + mine locations
(b) Local ΔWTD structure of hotspot 6
(c) Local ΔWTD structure of hotspot 3
(d) Local ΔWTD structure of hotspot 1

Core variable:
ΔWTD = S4 - S1
Positive ΔWTD means groundwater table depth increases, i.e., groundwater becomes deeper.
"""

import os
import warnings
import traceback
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from scipy import signal, stats, ndimage
from scipy.ndimage import gaussian_filter
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import rasterio
from rasterio.transform import from_bounds
warnings.filterwarnings("ignore")

# 0. Global style

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

TITLE_SIZE = 12
TICK_SIZE = 10
LEGEND_SIZE = 10
LABEL_SIZE = 9

# 1. Paths

npy_path = r"../../2_codes_and_outputs/1_WTD_daily"
driver_path = r"./0_driver_csv"
basemap_path = r"./0_basemap"

script_dir = os.path.dirname(os.path.abspath(__file__))

baseline_file = os.path.join(npy_path, "S1_WTD_daily.npy")
case4_file = os.path.join(npy_path, "S4_WTD_daily.npy")

mine_point_file = os.path.join(driver_path, "mine_production_selected_data.csv")

possible_shp_paths = [
    os.path.join(basemap_path, "boundary_WGS.shp"),
    os.path.join(driver_path, "boundary_WGS.shp"),
    os.path.join(script_dir, "boundary_WGS.shp")
]
possible_river_paths = [
    os.path.join(basemap_path, "all_river_mao_clip.shp"),
    os.path.join(driver_path, "all_river_mao_clip.shp"),
    os.path.join(script_dir, "all_river_mao_clip.shp")
]

out_png_dir = os.path.join(script_dir, "2_3_zonghetu2")
os.makedirs(out_png_dir, exist_ok=True)

# 2. Spatial extent

lon_min, lon_max = 107.3, 110.6
lat_min, lat_max = 37.4, 39.4

# 3. Colors

GI_COLORS = {
    "cold99": "#08306B",
    "cold95": "#2171B5",
    "cold90": "#6BAED6",
    "ns":     "#F2F2F2",
    "hot90":  "#FB6A4A",
    "hot95":  "#CB181D",
    "hot99":  "#99000D",
}

OPEN_PIT_COLOR = "#08306B"
UNDERGROUND_COLOR = "black"

LOCAL_VMIN = -0.05
LOCAL_VMAX = 0.20

DELTA_CMAP = LinearSegmentedColormap.from_list(
    "delta_wtd_blue_white_red",
    [
        (0.00, "#A6CEE3"),
        (0.20, "#FFFFFF"),
        (0.42, "#FEE5D9"),
        (0.65, "#FCAE91"),
        (0.84, "#FB6A4A"),
        (1.00, "#CB181D")
    ]
)

# 3.1 Excel points to be labeled on panel (a)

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

# hotspot 1-9 -> A-I
HOTSPOT_LABEL_MAP = {
    1: "A",
    2: "B",
    3: "C",
    4: "D",
    5: "E",
    6: "F",
    7: "G",
    8: "H",
    9: "I"
}

# 4. Basic tools

def find_shp():
    for path in possible_shp_paths:
        if os.path.exists(path):
            print(f"Found boundary shapefile: {path}")
            return path
    print("Warning: Boundary shapefile not found.")
    return None


def load_boundary():
    shp_path = find_shp()
    if shp_path is None:
        return None

    try:
        gdf = gpd.read_file(shp_path)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326", allow_override=True)
        else:
            if "4326" not in str(gdf.crs) and "WGS 84" not in str(gdf.crs):
                gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except Exception as e:
        print(f"Error: Failed to read boundary shapefile: {e}")
        traceback.print_exc()
        return None

def find_river_shp():
    for path in possible_river_paths:
        if os.path.exists(path):
            print(f"Found river shapefile: {path}")
            return path
    print("Warning: River shapefile not found.")
    return None


def load_river():
    river_path = find_river_shp()
    if river_path is None:
        return None

    try:
        gdf = gpd.read_file(river_path)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326", allow_override=True)
        else:
            if "4326" not in str(gdf.crs) and "WGS 84" not in str(gdf.crs):
                gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except Exception as e:
        print(f"Error: Failed to read river shapefile: {e}")
        traceback.print_exc()
        return None
def format_geo_axis(ax, local=False):
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{x:.1f}°E" if local else f"{int(x)}°E")
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda y, pos: f"{y:.1f}°N" if local else f"{int(y)}°N")
    )

    if not local:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_xticks([108, 109, 110])
        ax.set_yticks([38, 39])

    else:
        # Keep local map bounds and use 0.2-degree ticks.
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()

        xtick_start = np.ceil(xmin / 0.2) * 0.2
        xtick_end   = np.floor(xmax / 0.2) * 0.2
        ytick_start = np.ceil(ymin / 0.2) * 0.2
        ytick_end   = np.floor(ymax / 0.2) * 0.2

        xticks = np.arange(xtick_start, xtick_end + 1e-9, 0.2)
        yticks = np.arange(ytick_start, ytick_end + 1e-9, 0.2)

        ax.set_xticks(xticks)
        ax.set_yticks(yticks)

    ax.tick_params(axis="both", labelsize=TICK_SIZE, length=4, width=1.0, direction="out")

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def make_lonlat_grid(ny, nx):
    lon = np.linspace(lon_min, lon_max, nx)
    lat = np.linspace(lat_max, lat_min, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)
    return lon, lat, lon2d, lat2d

def save_float_array_to_tif(array, out_tif, nodata=-9999.0):
    """
    Save a continuous numerical 2D array to GeoTIFF.
    CRS: EPSG:4326
    Extent: lon_min, lon_max, lat_min, lat_max
    """

    ny, nx = array.shape

    transform = from_bounds(
        lon_min, lat_min,
        lon_max, lat_max,
        nx, ny
    )

    out_arr = array.copy().astype("float32")
    out_arr[~np.isfinite(out_arr)] = nodata

    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=ny,
        width=nx,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata,
        compress="lzw"
    ) as dst:
        dst.write(out_arr, 1)

    print(f"Numerical GeoTIFF saved: {out_tif}")

def excel_col_to_index(col_letters):
    """
    Convert Excel column letters to 0-based column index.
    Examples:
    A -> 0
    B -> 1
    Z -> 25
    AA -> 26
    EX -> ...
    """
    col_letters = str(col_letters).strip().upper()
    num = 0
    for ch in col_letters:
        if "A" <= ch <= "Z":
            num = num * 26 + (ord(ch) - ord("A") + 1)
    return num - 1  # convert to 0-based index


def excel_point_to_lonlat(col_letters, row_number, nx, ny):
    """
    Convert Excel-style grid location (e.g. EX, 126)
    to map lon/lat based on the model grid.

    Assumption:
    - Excel columns correspond to model columns from left to right
    - Excel row 1 corresponds to the first/top row of the grid
    """
    col_idx = excel_col_to_index(col_letters)
    row_idx = int(row_number) - 1  # Excel row starts from 1

    # keep inside domain
    col_idx = max(0, min(nx - 1, col_idx))
    row_idx = max(0, min(ny - 1, row_idx))

    lon, lat, lon2d, lat2d = make_lonlat_grid(ny, nx)
    return lon2d[row_idx, col_idx], lat2d[row_idx, col_idx], row_idx, col_idx
def load_mine_points(mine_csv):
    df = pd.read_csv(mine_csv, encoding="gbk")

    print("Mine CSV columns:", list(df.columns))

    df = df[["lon", "lat", "method"]].copy()
    df["mine_id"] = np.arange(1, len(df) + 1)

    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["method"] = pd.to_numeric(df["method"], errors="coerce")

    df = df.dropna(subset=["lon", "lat", "method"]).copy()
    df["method"] = df["method"].astype(int)

    df = df[
        (df["lon"] >= lon_min) & (df["lon"] <= lon_max) &
        (df["lat"] >= lat_min) & (df["lat"] <= lat_max)
    ].copy()

    print(f"Valid mine points in study area: {len(df)}")
    print(df.head())

    return df

# 5. Gi* hotspot calculation

def calculate_gi_star(data, mask, distance_deg=0.1):
    ny, nx = data.shape

    lon_per_pixel = (lon_max - lon_min) / nx
    lat_per_pixel = (lat_max - lat_min) / ny

    radius_lon = int(np.ceil(distance_deg / lon_per_pixel))
    radius_lat = int(np.ceil(distance_deg / lat_per_pixel))
    radius = max(radius_lon, radius_lat)

    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (x * x + y * y <= radius * radius).astype(float)

    valid_mask = mask.astype(float)
    n_valid = signal.convolve2d(valid_mask, kernel, mode="same", boundary="fill")
    local_sum = signal.convolve2d(np.nan_to_num(data), kernel, mode="same", boundary="fill")

    global_mean = np.nanmean(data[mask])
    global_std = np.nanstd(data[mask])

    z_scores = np.full_like(data, np.nan, dtype=np.float32)
    p_values = np.full_like(data, np.nan, dtype=np.float32)

    for i in range(ny):
        for j in range(nx):
            if mask[i, j] and n_valid[i, j] > 1 and global_std > 0:
                z_scores[i, j] = (local_sum[i, j] / n_valid[i, j] - global_mean) / (
                    global_std / np.sqrt(n_valid[i, j] + 1e-10)
                )
                p_values[i, j] = 2 * (1 - stats.norm.cdf(abs(z_scores[i, j])))

    return p_values, z_scores


def classify_gi_hotcold(z_scores, p_values, mask):
    cls = np.full(z_scores.shape, 3, dtype=np.int16)
    cls[~mask] = -9999

    hot99 = mask & (z_scores > 0) & (p_values <= 0.01)
    hot95 = mask & (z_scores > 0) & (p_values > 0.01) & (p_values <= 0.05)
    hot90 = mask & (z_scores > 0) & (p_values > 0.05) & (p_values <= 0.10)

    cold99 = mask & (z_scores < 0) & (p_values <= 0.01)
    cold95 = mask & (z_scores < 0) & (p_values > 0.01) & (p_values <= 0.05)
    cold90 = mask & (z_scores < 0) & (p_values > 0.05) & (p_values <= 0.10)

    cls[cold99] = 0
    cls[cold95] = 1
    cls[cold90] = 2
    cls[hot90] = 4
    cls[hot95] = 5
    cls[hot99] = 6

    return cls

# 6. Hotspot component identification

def label_hotspot_components(class_map, delta_wtd, min_pixels=8):
    hot_mask = np.isin(class_map, [4, 5, 6])

    structure = np.ones((3, 3), dtype=int)
    labeled, nlab = ndimage.label(hot_mask, structure=structure)

    records = []
    new_label = np.zeros_like(labeled, dtype=np.int32)

    current_id = 1
    for lab in range(1, nlab + 1):
        pix = labeled == lab
        count = int(np.sum(pix))

        if count < min_pixels:
            continue

        mean_delta = float(np.nanmean(delta_wtd[pix]))
        max_delta = float(np.nanmax(delta_wtd[pix]))

        rows, cols = np.where(pix)
        center_row = int(np.round(np.mean(rows)))
        center_col = int(np.round(np.mean(cols)))

        records.append({
            "hotspot_id": current_id,
            "pixel_count": count,
            "mean_delta_wtd": mean_delta,
            "max_delta_wtd": max_delta,
            "center_row": center_row,
            "center_col": center_col,
            "row_min": int(rows.min()),
            "row_max": int(rows.max()),
            "col_min": int(cols.min()),
            "col_max": int(cols.max())
        })

        new_label[pix] = current_id
        current_id += 1

    df = pd.DataFrame(records)

    if len(df) > 0:
        df = df.sort_values("pixel_count", ascending=False).reset_index(drop=True)

        old_to_new = {int(row["hotspot_id"]): i + 1 for i, row in df.iterrows()}

        relabeled = np.zeros_like(new_label, dtype=np.int32)
        for old_id, new_id in old_to_new.items():
            relabeled[new_label == old_id] = new_id

        df["hotspot_id"] = np.arange(1, len(df) + 1)
        hotspot_label = relabeled
    else:
        hotspot_label = new_label

    return hotspot_label, df


def get_hotspot_window(hotspot_label, hotspot_id, ny, nx, pad_pixels=18):
    rows, cols = np.where(hotspot_label == hotspot_id)

    if len(rows) == 0:
        raise ValueError(f"Hotspot {hotspot_id} not found.")

    r0 = max(rows.min() - pad_pixels, 0)
    r1 = min(rows.max() + pad_pixels, ny - 1)
    c0 = max(cols.min() - pad_pixels, 0)
    c1 = min(cols.max() + pad_pixels, nx - 1)

    return r0, r1, c0, c1


def summarize_hotspots_with_mines(hotspot_label, delta_wtd, mine_df):
    ny, nx = hotspot_label.shape
    lon, lat, lon2d, lat2d = make_lonlat_grid(ny, nx)

    mean_lat = (lat_min + lat_max) / 2.0
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * np.cos(np.deg2rad(mean_lat))

    dlon = (lon_max - lon_min) / nx
    dlat = (lat_max - lat_min) / ny

    cell_width_km = dlon * km_per_deg_lon
    cell_height_km = dlat * km_per_deg_lat
    cell_area_km2 = cell_width_km * cell_height_km

    records = []

    hotspot_ids = sorted([int(i) for i in np.unique(hotspot_label) if i > 0])

    for hid in hotspot_ids:
        pix = hotspot_label == hid
        cell_count = int(np.sum(pix))

        if cell_count == 0:
            continue

        center_lon = float(np.nanmean(lon2d[pix]))
        center_lat = float(np.nanmean(lat2d[pix]))

        area_km2 = cell_count * cell_area_km2

        dx_km = (lon2d[pix] - center_lon) * km_per_deg_lon
        dy_km = (lat2d[pix] - center_lat) * km_per_deg_lat
        distances_km = np.sqrt(dx_km ** 2 + dy_km ** 2)
        impact_radius_km = float(np.nanmax(distances_km))

        mine_count = 0
        open_pit = 0
        underground = 0

        for _, row in mine_df.iterrows():
            m_lon = row["lon"]
            m_lat = row["lat"]
            m_method = int(row["method"])

            col = int(np.round((m_lon - lon_min) / (lon_max - lon_min) * (nx - 1)))
            row_idx = int(np.round((lat_max - m_lat) / (lat_max - lat_min) * (ny - 1)))

            if row_idx < 0 or row_idx >= ny or col < 0 or col >= nx:
                continue

            if hotspot_label[row_idx, col] == hid:
                mine_count += 1
                if m_method == 1:
                    open_pit += 1
                elif m_method == 2:
                    underground += 1

        records.append({
            "id": hid,
            "lon": round(center_lon, 2),
            "lat": round(center_lat, 2),
            "cell_count": cell_count,
            "Hotspot_area_km2": round(area_km2, 2),
            "impact_radius_km": round(impact_radius_km, 2),
            "mine_count": mine_count,
            "open_pit": open_pit,
            "underground": underground
        })

    return pd.DataFrame(records)

# 7. Plot functions

def plot_gi_map(ax, class_map, hotspot_label, mine_df, gdf_boundary=None, gdf_river=None):
    cmap = ListedColormap([
        GI_COLORS["cold99"],
        GI_COLORS["cold95"],
        GI_COLORS["cold90"],
        GI_COLORS["ns"],
        GI_COLORS["hot90"],
        GI_COLORS["hot95"],
        GI_COLORS["hot99"]
    ])
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)

    show_map = np.where(class_map == -9999, np.nan, class_map)

    ax.imshow(
        show_map,
        cmap=cmap,
        norm=norm,
        origin="upper",
        extent=[lon_min, lon_max, lat_min, lat_max],
        interpolation="nearest",
        zorder=1
    )

    # -----------------------------------------------------
    # Hotspot 1-9 range: gray outline + light gray hatching
    # -----------------------------------------------------
    target_hotspot_mask = (hotspot_label >= 1) & (hotspot_label <= 9)

    if np.any(target_hotspot_mask):
        ax.contourf(
            target_hotspot_mask.astype(float),
            levels=[0.5, 1.5],
            colors="none",
            hatches=["///"],
            origin="upper",
            extent=[lon_min, lon_max, lat_min, lat_max],
            zorder=3
        )

        for collection in ax.collections:
            try:
                collection.set_edgecolor("#BDBDBD")
                collection.set_linewidth(0.0)
            except Exception:
                pass

        ax.contour(
            target_hotspot_mask.astype(float),
            levels=[0.5],
            colors="#7F7F7F",
            linewidths=0.85,
            origin="upper",
            extent=[lon_min, lon_max, lat_min, lat_max],
            zorder=4
        )

    # -----------------------------------------------------
    # Mine points
    # -----------------------------------------------------
    open_df = mine_df[mine_df["method"] == 1]
    under_df = mine_df[mine_df["method"] == 2]

    ax.scatter(
        open_df["lon"], open_df["lat"],
        marker="^", s=35,
        facecolor=OPEN_PIT_COLOR, edgecolor="black", linewidth=0.4,
        zorder=7
    )

    ax.scatter(
        under_df["lon"], under_df["lat"],
        marker="o", s=28,
        facecolor=UNDERGROUND_COLOR, edgecolor="white", linewidth=0.35,
        zorder=7
    )

    if gdf_river is not None:
        gdf_river.plot(
            ax=ax,
            color="#2B83BA",
            linewidth=0.65,
            alpha=0.95,
            zorder=8
        )
    if gdf_river is not None:
        gdf_river.plot(
            ax=ax,
            color="#2B83BA",
            linewidth=0.55,
            alpha=0.95,
            zorder=8
        )
    if gdf_boundary is not None:
        gdf_boundary.plot(ax=ax, edgecolor="black", linewidth=1.0, facecolor="none", zorder=9)

    # -----------------------------------------------------
    # Hotspot labels: 1-9 -> A-I
    # move labels to the lower-left side with leader lines
    # -----------------------------------------------------
    lon, lat, lon2d, lat2d = make_lonlat_grid(*class_map.shape)

    for hid in np.unique(hotspot_label):
        if hid == 0 or hid > 9:
            continue

        pix = hotspot_label == hid

        # hotspot centroid
        cy = np.nanmean(lat2d[pix])
        cx = np.nanmean(lon2d[pix])

        label_text = HOTSPOT_LABEL_MAP.get(int(hid), str(hid))

        # Offset the label slightly down and left from the center.
        dx = 0.06
        dy = 0.04

        label_x = max(lon_min + 0.03, cx - dx)
        label_y = max(lat_min + 0.03, cy - dy)

        ax.annotate(
            label_text,
            xy=(cx, cy),
            xytext=(label_x, label_y),
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="black",
            bbox=dict(
                facecolor="white",
                edgecolor="black",
                boxstyle="round,pad=0.18",
                lw=0.5,
                alpha=0.95
            ),
            zorder=10
        )

    # -----------------------------------------------------
    # Add 15 Excel points and label them as 1-15
    # -----------------------------------------------------
    ny, nx = class_map.shape

    for i, (col_letters, row_number) in enumerate(points, start=1):
        px_lon, px_lat, row_idx, col_idx = excel_point_to_lonlat(col_letters, row_number, nx, ny)

        # point marker
        ax.scatter(
            px_lon, px_lat,
            marker="s",
            s=22,
            facecolor="yellow",
            edgecolor="black",
            linewidth=0.55,
            zorder=11
        )

        # numeric label
        ax.text(
            px_lon + 0.03,
            px_lat + 0.02,
            str(i),
            ha="left", va="center",
            fontsize=8.0,
            fontweight="bold",
            color="black",
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                pad=0.15,
                alpha=0.85
            ),
            zorder=12
        )

    format_geo_axis(ax, local=False)


def plot_local_delta_contour(
    ax,
    delta_wtd,
    hotspot_label,
    hotspot_id,
    mine_df,
    gdf_boundary=None,
    gdf_river=None,
    pad_pixels=18,
    vmin=LOCAL_VMIN,
    vmax=LOCAL_VMAX,
    smooth_sigma=0.8,
    title="",
    rank_to_label=1
):
    ny, nx = delta_wtd.shape
    lon, lat, lon2d, lat2d = make_lonlat_grid(ny, nx)

    r0, r1, c0, c1 = get_hotspot_window(hotspot_label, hotspot_id, ny, nx, pad_pixels=pad_pixels)

    sub_delta = delta_wtd[r0:r1 + 1, c0:c1 + 1].copy()
    sub_hs = hotspot_label[r0:r1 + 1, c0:c1 + 1].copy()
    sub_lon = lon2d[r0:r1 + 1, c0:c1 + 1]
    sub_lat = lat2d[r0:r1 + 1, c0:c1 + 1]

    valid = np.isfinite(sub_delta)
    fill_value = np.nanmean(sub_delta[valid])
    sub_smooth = gaussian_filter(np.where(valid, sub_delta, fill_value), sigma=smooth_sigma)
    sub_smooth[~valid] = np.nan

    levels_fill = np.linspace(vmin, vmax, 26)
    levels_line = np.linspace(vmin, vmax, 6)

    im = ax.contourf(
        sub_lon, sub_lat, sub_smooth,
        levels=levels_fill,
        cmap=DELTA_CMAP,
        norm=TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax),
        extend="both",
        zorder=1
    )

    ax.contour(
        sub_lon, sub_lat, sub_smooth,
        levels=levels_line,
        colors="black",
        linewidths=0.42,
        alpha=0.58,
        zorder=2
    )

    selected = (sub_hs == hotspot_id)

    if np.any(selected):
        ax.contour(
            sub_lon, sub_lat, selected.astype(float),
            levels=[0.5],
            colors="black",
            linewidths=1.15,
            zorder=4
        )

    all_hot = sub_hs > 0
    if np.any(all_hot):
        ax.contour(
            sub_lon, sub_lat, all_hot.astype(float),
            levels=[0.5],
            colors="gray",
            linewidths=0.55,
            linestyles="--",
            zorder=3
        )

    x_min, x_max = np.nanmin(sub_lon), np.nanmax(sub_lon)
    y_min, y_max = np.nanmin(sub_lat), np.nanmax(sub_lat)

    dx_text = (x_max - x_min) * 0.045
    dy_text = (y_max - y_min) * 0.070

    if np.any(selected):
        selected_delta = np.where(selected, sub_delta, np.nan)

        if np.any(np.isfinite(selected_delta)):
            finite_vals = selected_delta[np.isfinite(selected_delta)]
            unique_vals = np.unique(finite_vals)
            unique_vals = np.sort(unique_vals)[::-1]

            if rank_to_label <= len(unique_vals):
                target_val = unique_vals[rank_to_label - 1]
            else:
                target_val = unique_vals[-1]

            candidate = np.where(np.isclose(selected_delta, target_val, rtol=1e-8, atol=1e-10))
            max_row = candidate[0][0]
            max_col = candidate[1][0]

            max_lon = sub_lon[max_row, max_col]
            max_lat = sub_lat[max_row, max_col]

            ax.scatter(
                max_lon, max_lat,
                marker="*",
                s=72,
                facecolor="white",
                edgecolor="black",
                linewidth=0.7,
                zorder=8
            )

            label_text = f"Max={target_val:.3f} m"

            ax.annotate(
                label_text,
                xy=(max_lon, max_lat),
                xytext=(max_lon + dx_text, max_lat - dy_text),
                ha="left",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="black",
                bbox=dict(
                    facecolor="white",
                    edgecolor="black",
                    boxstyle="round,pad=0.18",
                    lw=0.45,
                    alpha=0.92
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color="black",
                    lw=0.65,
                    shrinkA=2,
                    shrinkB=2
                ),
                zorder=9
            )

    local_mines = mine_df[
        (mine_df["lon"] >= x_min) & (mine_df["lon"] <= x_max) &
        (mine_df["lat"] >= y_min) & (mine_df["lat"] <= y_max)
    ]

    open_df = local_mines[local_mines["method"] == 1]
    under_df = local_mines[local_mines["method"] == 2]

    ax.scatter(
        open_df["lon"], open_df["lat"],
        marker="^", s=42,
        facecolor=OPEN_PIT_COLOR, edgecolor="black", linewidth=0.45,
        zorder=7
    )

    ax.scatter(
        under_df["lon"], under_df["lat"],
        marker="o", s=34,
        facecolor=UNDERGROUND_COLOR, edgecolor="white", linewidth=0.35,
        zorder=7
    )

    if gdf_boundary is not None:
        gdf_boundary.plot(ax=ax, edgecolor="black", linewidth=0.8, facecolor="none", zorder=8)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold", pad=6)

    format_geo_axis(ax, local=True)

    return im


def add_right_legend(fig, legend_rect):
    ax_leg = fig.add_axes(legend_rect)
    ax_leg.axis("off")

    handles = [
        Patch(facecolor=GI_COLORS["hot99"], edgecolor="black", label="Hot spot (99% confidence)"),
        Patch(facecolor=GI_COLORS["hot95"], edgecolor="black", label="Hot spot (95% confidence)"),
        Patch(facecolor=GI_COLORS["hot90"], edgecolor="black", label="Hot spot (90% confidence)"),
        Patch(facecolor=GI_COLORS["cold99"], edgecolor="black", label="Cold spot (99% confidence)"),
        Patch(facecolor=GI_COLORS["cold95"], edgecolor="black", label="Cold spot (95% confidence)"),
        Patch(facecolor=GI_COLORS["cold90"], edgecolor="black", label="Cold spot (90% confidence)"),
        Patch(facecolor=GI_COLORS["ns"], edgecolor="black", label="Not significant"),
        Patch(facecolor="white", edgecolor="#7F7F7F", hatch="///", label="Hotspot area (A-I)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=OPEN_PIT_COLOR,
               markeredgecolor="black", markersize=7, label="Open-pit mining"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=UNDERGROUND_COLOR,
               markeredgecolor="white", markersize=7, label="Underground mining"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="yellow",
               markeredgecolor="black", markersize=7, label="Points 1-15"),
        Line2D([0], [0], color="#2B83BA", lw=1.4, label="River"),
        Line2D([0], [0], color="black", lw=1.2, label="Selected hotspot boundary"),
        Line2D([0], [0], color="gray", lw=0.8, linestyle="--", label="Other hotspot boundary"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=9, label="Maximum ΔWTD")
    ]

    ax_leg.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=12,
        handlelength=1.4,
        labelspacing=0.75,
        borderaxespad=0.0
    )


def add_colorbar(fig, cbar_ax, contour_im):
    cbar = fig.colorbar(contour_im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(r"$\Delta$WTD (S4 - S1, m)", fontsize=LEGEND_SIZE)
    cbar.set_ticks([-0.05, 0.00, 0.05, 0.10, 0.15, 0.20])
    cbar.ax.tick_params(labelsize=LEGEND_SIZE)

# 8. Main

def main():
    print("Loading data...")

    gdf_boundary = load_boundary()
    gdf_river = load_river()
    mine_df = load_mine_points(mine_point_file)

    baseline_data = np.load(baseline_file)
    case4_data = np.load(case4_file)

    _, ny, nx = baseline_data.shape
    mask = np.isfinite(baseline_data[0])

    baseline_avg = np.nanmean(baseline_data, axis=0)
    case4_avg = np.nanmean(case4_data, axis=0)

    delta_wtd_mine = case4_avg - baseline_avg
    delta_wtd_mine[~mask] = np.nan

    print("Calculating Gi* hotspot...")
    p_values, z_scores = calculate_gi_star(delta_wtd_mine, mask, distance_deg=0.1)
    gi_class = classify_gi_hotcold(z_scores, p_values, mask)

    # Save numerical GeoTIFFs for panel (a)


    # 1) Gi* z-score numerical field
    # Positive larger values indicate stronger clustering of high ΔWTD.
    # This is the numerical hotspot intensity behind panel (a).
    z_score_tif = os.path.join(out_png_dir, "mining_GiStar_zscore_numeric.tif")
    save_float_array_to_tif(
        z_scores,
        z_score_tif,
        nodata=-9999.0
    )

    # 2) Gi* p-value numerical field
    # Smaller values indicate higher statistical significance.
    p_value_tif = os.path.join(out_png_dir, "mining_GiStar_pvalue_numeric.tif")
    save_float_array_to_tif(
        p_values,
        p_value_tif,
        nodata=-9999.0
    )

    # 3) Original ΔWTD numerical field
    # Unit: m; positive values indicate groundwater table depth increase.
    delta_wtd_tif = os.path.join(out_png_dir, "mining_deltaWTD_S4_minus_S1_numeric.tif")
    save_float_array_to_tif(
        delta_wtd_mine,
        delta_wtd_tif,
        nodata=-9999.0
    )

    print("Labeling hotspot components...")
    hotspot_label, hotspot_df = label_hotspot_components(
        gi_class,
        delta_wtd_mine,
        min_pixels=8
    )

    hotspot_component_path = os.path.join(out_png_dir, "mining_hotspot_component_summary.csv")
    hotspot_df.to_csv(hotspot_component_path, index=False, encoding="utf-8-sig")
    print(f"Hotspot component summary saved: {hotspot_component_path}")

    hotspot_summary_df = summarize_hotspots_with_mines(
        hotspot_label=hotspot_label,
        delta_wtd=delta_wtd_mine,
        mine_df=mine_df
    )

    hotspot_mine_table_path = os.path.join(out_png_dir, "mining_hotspot_patch_mine_summary.csv")
    hotspot_summary_df.to_csv(hotspot_mine_table_path, index=False, encoding="utf-8-sig")
    print(f"Hotspot patch-mine summary saved: {hotspot_mine_table_path}")
    print(hotspot_summary_df)

    # Select typical hotspots
    # b: hotspot 6, compact/local hotspot
    # c: hotspot 3, regional/multi-point hotspot
    # d: hotspot 1, largest composite mining hotspot

    TYPICAL_HOTSPOT_IDS = [6, 3, 1]

    available_ids = set(hotspot_df["hotspot_id"].astype(int).tolist()) if len(hotspot_df) > 0 else set()
    selected_ids = [hid for hid in TYPICAL_HOTSPOT_IDS if hid in available_ids]

    if len(selected_ids) < 3:
        selected_ids = hotspot_df["hotspot_id"].astype(int).head(3).tolist()

    if len(selected_ids) < 3:
        raise ValueError("Fewer than three hotspot components were detected. Please reduce min_pixels or check ΔWTD data.")

    hid1, hid2, hid3 = selected_ids[0], selected_ids[1], selected_ids[2]

    # Figure layout

    fig = plt.figure(figsize=(13.2, 10.6))

    # Panel a: moved left to leave right space for legend
    ax_main = fig.add_axes([0.055, 0.50, 0.69, 0.42])

    # Right legend beside panel a
    legend_rect = [0.665, 0.515, 0.215, 0.38]

    # Panels b, c, d
    ax_b = fig.add_axes([0.125, 0.18, 0.285, 0.24])
    ax_c = fig.add_axes([0.355, 0.18, 0.285, 0.24])
    ax_d = fig.add_axes([0.625, 0.18, 0.285, 0.24])

    # Colorbar under local panels
    cbar_ax = fig.add_axes([0.29, 0.125, 0.44, 0.018])

    # Panel a
    plot_gi_map(
        ax_main,
        gi_class,
        hotspot_label,
        mine_df,
        gdf_boundary=gdf_boundary,
        gdf_river=gdf_river
    )

    ax_main.set_title(
        "(a) Mining-induced ΔWTD Gi* hotspots and mine locations",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=7
    )

    add_right_legend(fig, legend_rect)

    # Panel b: hotspot 6, Max
    im_b = plot_local_delta_contour(
        ax_b,
        delta_wtd_mine,
        hotspot_label,
        hotspot_id=hid1,
        mine_df=mine_df,
        gdf_boundary=gdf_boundary,
        gdf_river=gdf_river,
        pad_pixels=20,
        vmin=LOCAL_VMIN,
        vmax=LOCAL_VMAX,
        smooth_sigma=0.8,
        title="(b) Single-center (hotspot F)",
        rank_to_label=1
    )

    # Panel c: hotspot 3, Max
    im_c = plot_local_delta_contour(
        ax_c,
        delta_wtd_mine,
        hotspot_label,
        hotspot_id=hid2,
        mine_df=mine_df,
        gdf_boundary=gdf_boundary,
        gdf_river=gdf_river,
        pad_pixels=20,
        vmin=LOCAL_VMIN,
        vmax=LOCAL_VMAX,
        smooth_sigma=0.8,
        title="(c) Regional hotspot (hotspot C)",
        rank_to_label=1
    )

    # Panel d: hotspot 1, Max
    im_d = plot_local_delta_contour(
        ax_d,
        delta_wtd_mine,
        hotspot_label,
        hotspot_id=hid3,
        mine_df=mine_df,
        gdf_boundary=gdf_boundary,
        gdf_river=gdf_river,
        pad_pixels=20,
        vmin=LOCAL_VMIN,
        vmax=LOCAL_VMAX,
        smooth_sigma=0.8,
        title="(d) Composite-impact hotspot (hotspot A)",
        rank_to_label=1
    )

    add_colorbar(fig, cbar_ax, im_d)

    out_png = os.path.join(out_png_dir, "Mining_hotspot_composite_map.png")
    out_pdf = os.path.join(out_png_dir, "Mining_hotspot_composite_map.pdf")

    plt.savefig(out_png, dpi=900, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=900, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved: {out_png}")
    print(f"Figure saved: {out_pdf}")


if __name__ == "__main__":
    main()
