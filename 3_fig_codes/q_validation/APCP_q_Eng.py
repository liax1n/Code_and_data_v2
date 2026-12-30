import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# File paths
STATIONS = [
    ("APCP_q_csv/1shenmu.csv", "(c) SM", (0, 100), None),
    ("APCP_q_csv/5hengshan.csv", "(d) HS", (0, 14), np.arange(0, 15, 2))
]
OUTPUT_FILE = "runoff_precip_comparison.png"
SHOW_FIGURE = True

# Plot settings
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 14,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular"
})


# Read station data
def read_station(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="gb18030")

    cols = ["PRE_Time_2020", "obs", "case1"]

    if not set(cols).issubset(df.columns):
        raise ValueError(f"{path}: required columns are {cols}.")

    if len(df) != 365:
        raise ValueError(f"{path}: expected 365 rows; found {len(df)}.")

    return df[cols].apply(pd.to_numeric, errors="raise").replace(
        [np.inf, -np.inf], np.nan
    )


# Plot time series
def main():
    time = pd.date_range("2018-10-01", periods=365)
    ticks = pd.to_datetime([
        "2018-10-01", "2019-01-01", "2019-04-01",
        "2019-07-01", "2019-09-30"
    ])
    labels = ["2018/10", "2019/01", "2019/04", "2019/07", "2019/10"]

    data = [read_station(station[0]) for station in STATIONS]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6), sharex=True)

    for i, (ax, station, df) in enumerate(zip(axes, STATIONS, data)):
        _, title, ylim, yticks = station

        # Streamflow
        ax.plot(time, df["obs"], color="black", linewidth=2, label="Obs")
        ax.plot(time, df["case1"], color="red", linewidth=2, label="Sim")
        ax.set_ylim(*ylim)

        if yticks is not None:
            ax.set_yticks(yticks)

        ax.set_ylabel("Streamflow (m$^3$ s$^{-1}$)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.tick_params(labelsize=14)

        if i == 0:
            ax.legend(loc="upper left", frameon=False, prop={"weight": "bold"})

        # Precipitation
        ax2 = ax.twinx()
        ax2.bar(time, df["PRE_Time_2020"], width=1, color="royalblue")
        ax2.set_ylim(100, 0)
        ax2.set_yticks([0, 10, 20, 30, 40])
        ax2.set_ylabel("Precipitation (mm day$^{-1}$)", fontweight="bold")

    axes[0].tick_params(labelbottom=True)
    axes[-1].set_xlim(time.min(), time.max())

    # Save figure
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=600)

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)
    print(f"Figure saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
