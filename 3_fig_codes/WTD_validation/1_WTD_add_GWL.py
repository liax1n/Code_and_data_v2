import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter


# Plot settings
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 18,
    "font.weight": "bold"
})


# File paths
npy_file = "./S1_WTD_daily.npy"
tif_product = "./1_product_tif/GWs_cn_1km-DEM_minus_WTD_0_202m.tif"
tif_gwl = "./1_product_tif/mean_WTD_resample_clip.tif"

out_png = "WTD_simulation_product_comparison.png"


# Read GeoTIFF
def read_tif(path):
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype(float).filled(np.nan)
        return data, src.bounds, src.transform, src.crs


# Load data
sim_mean = np.nanmean(np.load(npy_file), axis=0)

product, bounds, transform, crs = read_tif(tif_product)
gwl, _, gwl_transform, gwl_crs = read_tif(tif_gwl)

extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]


# Check grids
if not (sim_mean.shape == product.shape == gwl.shape):
    raise ValueError("Input grids have different shapes.")

if not transform.almost_equals(gwl_transform) or crs != gwl_crs:
    raise ValueError("GeoTIFF grids are not spatially aligned.")


# WTD difference
valid = np.isfinite(sim_mean) & np.isfinite(product)
diff = np.where(valid, sim_mean - product, np.nan)


# Colormaps
cmap_wtd = "viridis"

cmap_diff = LinearSegmentedColormap.from_list(
    "diff", ["darkgreen", "white", "saddlebrown"]
)

cmap_gwl = LinearSegmentedColormap.from_list(
    "gwl", ["#00441b", "#ffffff", "#4a1486"]
)


# Colorbar function
def add_colorbar(fig, ax, im, ticks, label):
    pos = ax.get_position()

    width = pos.width / 3
    height = 0.02
    left = pos.x0 + (pos.width - width) / 2 + 0.05
    bottom = pos.y0 - 0.06

    cax = fig.add_axes([left, bottom, width, height])

    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=16)

    fig.text(
        left - 0.03, bottom + height / 2,
        label,
        fontsize=16,
        fontweight="bold",
        ha="right",
        va="center"
    )


# Figure layout
fig = plt.figure(figsize=(14, 11))

positions = [
    [0.07, 0.58, 0.40, 0.38],
    [0.55, 0.58, 0.40, 0.38],
    [0.07, 0.15, 0.40, 0.38],
    [0.55, 0.15, 0.40, 0.38]
]

panels = [
    (sim_mean, cmap_wtd, 0, 80,
     "(a) ParFlow-CLM (WTD)", [0, 80], "WTD (m)"),

    (gwl, cmap_gwl, 880, 1400,
     "(b) GWs_cn_1km (GWL)", [880, 1400], "GWL (m)"),

    (product, cmap_wtd, 0, 100,
     "(c) GWs_cn_1km (WTD)", [0, 100], "WTD (m)"),

    (diff, cmap_diff, -100, 100,
     "(d) ParFlow-CLM - GWs_cn_1km",
     [-100, 0, 100], "WTD difference (m)")
]


# Axis ticks
xticks = np.arange(np.ceil(extent[0]), np.floor(extent[1]) + 1)
yticks = np.arange(np.ceil(extent[2]), np.floor(extent[3]) + 1)


# Plot maps
for pos, panel in zip(positions, panels):

    data, cmap, vmin, vmax, title, ticks, label = panel

    ax = fig.add_axes(pos)

    im = ax.imshow(
        data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        extent=extent
    )

    ax.set_title(title, pad=8, fontsize=17, fontweight="bold")

    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{int(x)}°E")
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: f"{int(y)}°N")
    )

    add_colorbar(fig, ax, im, ticks, label)


# Save figure
fig.savefig(out_png, dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved: {out_png}")