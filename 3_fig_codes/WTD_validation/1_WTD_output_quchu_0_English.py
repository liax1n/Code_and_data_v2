import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


# File paths
WTD_FILE = "S1_WTD_daily.npy"
GRID_FILE = "grid_in.csv"
OBS_FILE = "observation_2019.csv"

FIGURE_FILE = "1_WTD_frequency.png"


# Parameters
DAYS = [str(i) for i in range(1, 366)]
MAX_WTD = 60.0
BIN_WIDTH = 3.0
FIT_RAW_DATA = False
SHOW_FIGURE = True


# Plot settings
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.unicode_minus": False
})


# CSV reader
def read_csv(path):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unsupported CSV encoding: {path}")


# Extract daily WTD
def extract_wtd():

    data = np.load(WTD_FILE)
    grid = read_csv(GRID_FILE)
    obs = read_csv(OBS_FILE)

    if data.ndim != 3 or data.shape[0] != len(DAYS):
        raise ValueError(f"Expected 365 time steps; found {data.shape}.")

    if len(grid) != len(obs):
        raise ValueError("Grid and observation tables have different lengths.")

    # Check station order
    for col in ("编号", "station_id", "well_id"):
        if col in grid.columns and col in obs.columns:
            if not grid[col].astype(str).equals(obs[col].astype(str)):
                raise ValueError(f"Station order differs: {col}")

    # Grid indices
    indices = grid[["lat_grid", "lon_grid"]].to_numpy(dtype=float)

    if (
        not np.isfinite(indices).all()
        or not np.all(indices == np.floor(indices))
    ):
        raise ValueError("Grid indices must be finite integers.")

    lat, lon = indices.astype(int).T - 1

    if (
        np.any(lat < 0) or np.any(lat >= data.shape[1])
        or np.any(lon < 0) or np.any(lon >= data.shape[2])
    ):
        raise ValueError("Grid indices are out of range.")

    # Paired samples
    sim = data[:, lat, lon].T
    observed = obs[DAYS].to_numpy(dtype=float)

    valid = np.isfinite(observed) & np.isfinite(sim)

    if not valid.any():
        raise ValueError("No valid observation-simulation pairs.")

    print(f"WTD data shape: {data.shape}")
    print(f"Valid paired samples: {valid.sum():,}")

    return observed[valid], sim[valid]


# Frequency distribution
def plot_frequency(obs_raw, sim_raw):

    obs = np.minimum(obs_raw, MAX_WTD)
    sim = np.minimum(sim_raw, MAX_WTD)

    lower = np.floor(min(obs.min(), sim.min()))

    bins = np.arange(
        lower, MAX_WTD + BIN_WIDTH, BIN_WIDTH
    )

    if len(bins) < 2:
        bins = np.array([MAX_WTD - BIN_WIDTH, MAX_WTD])

    obs_counts, _ = np.histogram(obs, bins=bins)
    sim_counts, _ = np.histogram(sim, bins=bins)

    obs_freq = obs_counts / obs_counts.sum()
    sim_freq = sim_counts / sim_counts.sum()

    # Normal distribution fitting
    x = np.linspace(bins[0], bins[-1], 300)

    def fit_density(values):
        mean, std = norm.fit(values)

        return (
            norm.pdf(x, mean, std)
            if std > 0 else np.full_like(x, np.nan)
        )

    norm_obs = fit_density(obs_raw if FIT_RAW_DATA else obs)
    norm_sim = fit_density(sim_raw if FIT_RAW_DATA else sim)

    # Figure layout
    fig, ax1 = plt.subplots(figsize=(10, 6))

    centers = (bins[:-1] + bins[1:]) / 2
    width = BIN_WIDTH * 0.9

    # Frequency bars
    ax1.bar(
        centers,
        sim_freq,
        width=width,
        color="skyblue",
        edgecolor="black",
        label="Simulated",
        zorder=1
    )

    ax1.bar(
        centers,
        obs_freq,
        width=width,
        color="purple",
        alpha=0.7,
        edgecolor="black",
        label="Observed",
        zorder=2
    )

    ax1.set_xlabel("Water Table Depth (m)", fontsize=16)
    ax1.set_ylabel("Frequency", fontsize=16)

    ax1.set_ylim(0, 0.8)
    ax1.set_yticks(np.arange(0, 0.81, 0.1))
    ax1.tick_params(labelsize=14)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Density curves
    ax2 = ax1.twinx()

    ax2.plot(
        x,
        norm_sim,
        color="blue",
        linewidth=2.5,
        label="Simulated"
    )

    ax2.plot(
        x,
        norm_obs,
        color="purple",
        linestyle="--",
        linewidth=2.5,
        label="Observed"
    )

    ax2.set_ylabel("Density", fontsize=16)
    ax2.set_ylim(0, 0.06)
    ax2.tick_params(labelsize=14)

    # Legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        fontsize=14,
        loc="upper left",
        bbox_to_anchor=(0.1, 1)
    )

    # Save figure
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=600)

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)

    print(f"Figure saved: {FIGURE_FILE}")


# Main workflow
def main():

    obs, sim = extract_wtd()
    plot_frequency(obs, sim)


if __name__ == "__main__":
    main()