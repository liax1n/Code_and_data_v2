import numpy as np
import rasterio
from rasterio.features import rasterize
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy.stats import pearsonr, spearmanr


# File paths
TIF_PF = "./1_ET_npy/ET_daily_all1.tif"
TIF_TSEB = "./1_ET_tif/product1_TSEB-SM.tif"
TIF_GLASS = "./1_ET_tif/product2_Glass.tif"
SHP_FILE = "./boundary/MUUS.shp"
OUTPUT_PNG = "ET_product_comparison.png"

# Plot settings
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular"
})


# Read GeoTIFF
def read_tif(path):
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype(float).filled(np.nan)
        data[~np.isfinite(data)] = np.nan
        return data, src.transform, src.crs, src.bounds


# Load and check grids
def load_data():
    pf, transform, crs, bounds = read_tif(TIF_PF)
    products = []

    if crs is None or not crs.is_geographic:
        raise ValueError("The ParFlow-CLM raster must use a geographic CRS.")

    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError("Expected north-up rasters with increasing longitude.")

    for path in (TIF_TSEB, TIF_GLASS):

        data, t, c, _ = read_tif(path)

        # Check array shape
        if data.shape != pf.shape:
            raise ValueError(f"Different grid shapes: {path}")

        # Check spatial metadata
        if not t.almost_equals(transform):
            print(f"Warning: Different grid transforms: {path}")
            print("Reference transform:", repr(transform))
            print("Product transform:", repr(t))

        if c != crs:
            print(f"Warning: Different CRS: {path}")
            print("Reference CRS:", crs)
            print("Product CRS:", c)

        products.append(data)

    boundary = gpd.read_file(SHP_FILE)

    if boundary.crs is None:
        raise ValueError("The MUUS boundary has no CRS.")

    if boundary.crs != crs:
        boundary = boundary.to_crs(crs)

    boundary = boundary[boundary.geometry.notna() & ~boundary.geometry.is_empty].copy()
    if boundary.empty:
        raise ValueError("The MUUS boundary is empty.")

    # Rasterize boundary
    inside = rasterize(
        [(geom, 1) for geom in boundary.geometry],
        out_shape=pf.shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8
    ).astype(bool)

    if not inside.any():
        raise ValueError("No raster pixels overlap the MUUS boundary.")

    print(f"Boundary pixels: {inside.sum()} / {inside.size} "
          f"({inside.mean() * 100:.2f}%)")

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    return pf, *products, boundary, inside, extent


# ET metrics
def calculate_metrics(sim, product, name, mask=None):
    valid = np.isfinite(sim) & np.isfinite(product) & (sim > 0) & (product > 0)

    if mask is not None:
        valid &= mask

    sim, product = sim[valid], product[valid]

    if sim.size < 3:
        raise ValueError(f"Insufficient valid pixels for {name}.")

    error = sim - product
    sim_mean, product_mean = sim.mean(), product.mean()
    bias = error.mean()

    r = p_r = rho = p_rho = np.nan

    if np.ptp(sim) > 0 and np.ptp(product) > 0:
        r, p_r = pearsonr(sim, product)
        rho, p_rho = spearmanr(sim, product)

    metrics = {
        "Valid pixels": len(sim),
        "Pearson r": r,
        "Pearson p-value": p_r,
        "Spearman rho": rho,
        "Spearman p-value": p_rho,
        "Mean simulated ET": sim_mean,
        f"Mean {name} ET": product_mean,
        "Bias": bias,
        "Relative bias (%)": bias / product_mean * 100,
        "Underestimation (%)": -bias / product_mean * 100,
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "MAE": np.mean(np.abs(error))
    }

    region = "Inside MUUS" if mask is not None else "Whole domain"
    print(f"\n{region}: ParFlow-CLM vs. {name}")
    print("-" * 50)

    for label, value in metrics.items():
        if label == "Valid pixels":
            print(f"{label:<25}: {value:d}")
        elif "p-value" in label:
            print(f"{label:<25}: {value:.4e}")
        elif "(%)" in label:
            print(f"{label:<25}: {value:.2f}")
        elif label in ("Pearson r", "Spearman rho"):
            print(f"{label:<25}: {value:.4f}")
        else:
            print(f"{label:<25}: {value:.3f}")

    return metrics


# Summary for abstract
def print_summary(results):
    r_values = np.array([m["Pearson r"] for m in results])
    u_values = np.array([m["Underestimation (%)"] for m in results])

    print("\nValues for abstract (inside MUUS)")
    print("-" * 50)

    if np.isfinite(r_values).all():
        print(f"Spatial Pearson correlation range: {r_values.min():.3f}-{r_values.max():.3f}")
    else:
        print("Spatial Pearson correlation range: undefined")

    print(f"Regional mean ET underestimation range: {u_values.min():.1f}-{u_values.max():.1f}%")

    if np.all(u_values > 0) and np.isfinite(r_values).all():
        print(
            "\nSuggested abstract sentence:\n"
            "Within the MUUS boundary, spatial Pearson correlations between "
            "ParFlow-CLM and the two ET products ranged from "
            f"{r_values.min():.3f} to {r_values.max():.3f}, and mean simulated "
            "ET was lower than the product estimates by "
            f"{u_values.min():.1f}-{u_values.max():.1f}%."
        )
    elif np.any(u_values <= 0):
        print("The simulated ET was not lower than both products inside MUUS.")


# Colorbar
def add_bar(fig, ax, im, ticks, label=None):
    pos = ax.get_position()
    width, height = pos.width / 3, 0.02
    left = pos.x0 + (pos.width - width) / 2
    bottom = pos.y0 - 0.065

    cax = fig.add_axes([left, bottom, width, height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)

    for tick in cb.ax.get_xticklabels():
        tick.set_fontweight("bold")

    if label:
        fig.text(
            left - 0.04, bottom + 0.012, label,
            fontsize=13, ha="right", va="center", fontweight="bold"
        )


# ET maps
def plot_maps(pf, tseb, glass, boundary, extent):
    cmap_et = LinearSegmentedColormap.from_list("et", ["#c6dbef", "#08306b"])
    cmap_diff = LinearSegmentedColormap.from_list("diff", ["darkgreen", "white", "#4a1486"])

    panels = [
        (pf, cmap_et, 0, 400, "(a) ParFlow-CLM", "ET (mm yr$^{-1}$)"),
        (tseb, cmap_et, 0, 400, "(b) TSEB-SM", None),
        (glass, cmap_et, 0, 400, "(c) GLASS", None),
        (pf - tseb, cmap_diff, -300, 300, "(d) ParFlow-CLM - TSEB-SM",
         "ET difference\n(mm yr$^{-1}$)"),
        (pf - glass, cmap_diff, -300, 300, "(e) ParFlow-CLM - GLASS", None),
        (tseb - glass, cmap_diff, -200, 200, "(f) TSEB-SM - GLASS", None)
    ]

    fig = plt.figure(figsize=(14, 9))
    positions = [[x, y, 0.27, 0.30] for y in (0.60, 0.18) for x in (0.07, 0.36, 0.65)]

    for pos, (data, cmap, vmin, vmax, title, label) in zip(positions, panels):
        ax = fig.add_axes(pos)

        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                       origin="upper", extent=extent)

        boundary.boundary.plot(ax=ax, edgecolor="black", linewidth=0.8, zorder=5)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xticks([108, 109, 110])
        ax.set_yticks([38, 39])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}°E"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}°N"))

        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("normal")

        add_bar(fig, ax, im, [vmin, (vmin + vmax) / 2, vmax], label)

    fig.savefig(OUTPUT_PNG, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {OUTPUT_PNG}")


# Main workflow
def main():
    pf, tseb, glass, boundary, inside, extent = load_data()
    products = [("TSEB-SM", tseb), ("GLASS", glass)]

    for name, product in products:
        calculate_metrics(pf, product, name)

    results = [calculate_metrics(pf, product, name, inside) for name, product in products]
    print_summary(results)
    plot_maps(pf, tseb, glass, boundary, extent)


if __name__ == "__main__":
    main()
