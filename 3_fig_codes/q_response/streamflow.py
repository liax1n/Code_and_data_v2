from pathlib import Path
import csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Wedge, Circle


# File paths
SCENARIO_ROOT = Path("./1_case_sim")
OUT_DIR = Path(".")
SOURCE_MANIFEST = OUT_DIR / "source_manifest.txt"
OUT_FIG = OUT_DIR / "Streamflow_polar_sector_plot_final_v43.png"

# Parameters
SCENARIOS = [f"S{i}" for i in range(1, 9)]
STATIONS = {
    "1shenmu": "SM",
    "2gaojiabao": "GJB",
    "3zhaoshiyao": "ZSY",
    "4hanjiamao": "HJM",
    "5hengshan": "HS",
    "6dianshi": "DS"
}
EXPECTED_DAYS = 365
CSV_PATTERN = "*.csv"
SELECTED_CSV = {}  # Optional: station or (scenario, station) -> filename.
METRICS = ["Q5", "Q50", "Q95", "Mean", "CV"]
COMPARISONS = [
    ("S1", "S2", "(a) S1 relative to S2"),
    ("S3", "S1", "(b) S3 relative to S1"),
    ("S4", "S1", "(c) S4 relative to S1")
]
VLIM = 20
NUMBER_THRESHOLD = 2.0
WHITE_TEXT_THRESHOLD = 15.0
DPI = 400

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.linewidth": 1.0
})

CMAP = plt.get_cmap("RdBu_r")
NORM = mpl.colors.TwoSlopeNorm(vmin=-VLIM, vcenter=0, vmax=VLIM)


# Select input CSV
def select_csv(scenario, station):
    directory = SCENARIO_ROOT / scenario / station

    if not directory.is_dir():
        raise FileNotFoundError(f"Station directory not found: {directory}")

    chosen = SELECTED_CSV.get((scenario, station), SELECTED_CSV.get(station))

    if chosen is not None:
        path = directory / chosen
        if not path.is_file():
            raise FileNotFoundError(f"Selected CSV not found: {path}")
        return path

    files = sorted(p for p in directory.glob(CSV_PATTERN) if p.is_file())

    if len(files) != 1:
        raise ValueError(
            f"{scenario}/{station}: expected one CSV; found {len(files)}: "
            f"{[p.name for p in files]}. Set SELECTED_CSV or refine CSV_PATTERN."
        )

    return files[0]


# Read and align daily values
def read_daily(path):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            df = pd.read_csv(
                path, sep=None, engine="python",
                encoding=encoding, skip_blank_lines=False
            )
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Unsupported CSV encoding: {path}")

    df.columns = df.columns.str.strip().str.lower()
    day_col = "day" if "day" in df.columns else "time"

    if df.columns.duplicated().any():
        raise ValueError(f"{path}: duplicate column names.")

    if not {day_col, "obs", "sim"}.issubset(df.columns):
        raise ValueError(f"{path}: expected Day (or time), obs, and sim.")

    if len(df) != EXPECTED_DAYS:
        raise ValueError(f"{path}: expected {EXPECTED_DAYS} rows; found {len(df)}.")

    days = pd.to_numeric(df[day_col], errors="coerce").to_numpy(dtype=float)
    expected = np.arange(1, EXPECTED_DAYS + 1)

    if not np.array_equal(np.sort(days), expected):
        raise ValueError(f"{path}: day IDs must contain 1-{EXPECTED_DAYS} exactly once.")

    values = df[["obs", "sim"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)[np.argsort(days)]

    if not np.isfinite(values).all():
        raise ValueError(f"{path}: missing, nonnumeric, or infinite flow values.")

    return values.T


# Combine S1-S8 daily series
def aggregate_station_scenarios():
    tables, sources = {}, []

    for station in STATIONS:
        table = pd.DataFrame({"time": np.arange(1, EXPECTED_DAYS + 1)})

        for i, scenario in enumerate(SCENARIOS, 1):
            path = select_csv(scenario, station)
            obs, sim = read_daily(path)

            if i == 1:
                table["obs"] = obs
            else:
                same = np.isclose(obs, table["obs"].to_numpy(), rtol=1e-9, atol=1e-10)
                if not same.all():
                    bad_days = (np.flatnonzero(~same)[:10] + 1).tolist()
                    raise ValueError(
                        f"{path}: observations differ from S1; days: {bad_days}"
                    )

            column = f"case{i}"
            table[column] = sim
            sources.append([station, column, scenario, path.as_posix()])

        tables[station] = table

    # Save daily tables after validating all inputs.
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for station, table in tables.items():
        path = OUT_DIR / f"{station}.csv"
        table.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.15g")
        print(f"Daily table saved: {path}")

    with SOURCE_MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["station", "output_column", "scenario", "input_file"])
        writer.writerows(sources)
        f.write("\nDaily tables retain the input flow unit (e.g., m3/s).\n")
        f.write("case1-case8 correspond to S1-S8.\n")
        f.write("Each row contains daily values aligned by day ID.\n")
        f.write("No cumulative summation, averaging, differencing, or scaling is applied.\n")

    print(f"Manifest saved: {SOURCE_MANIFEST}")

    return tables


# Flow metrics
def get_flow_metrics(flow):
    flow = np.asarray(flow, dtype=float)
    flow = flow[np.isfinite(flow)]

    if not flow.size:
        return dict.fromkeys(METRICS, np.nan)

    mean = flow.mean()
    std = flow.std(ddof=1) if flow.size > 1 else 0.0
    q5, q50, q95 = np.percentile(flow, [95, 50, 5])

    return {
        "Mean": mean,
        "Q5": q5,
        "Q50": q50,
        "Q95": q95,
        "CV": std / mean if not np.isclose(mean, 0) else np.nan
    }


# Relative change (%)
def rel_change(a, b):
    if not np.isfinite(a) or not np.isfinite(b) or np.isclose(b, 0):
        return np.nan
    return (a - b) / b * 100


# Scenario responses
def calculate_changes(tables):
    responses = {title: {} for _, _, title in COMPARISONS}

    for station, table in tables.items():
        values = table[["case1", "case2", "case3", "case4"]].to_numpy(dtype=float)
        values = values[np.isfinite(values).all(axis=1)]

        metrics = {f"S{i}": get_flow_metrics(values[:, i - 1]) for i in range(1, 5)}

        for a, b, title in COMPARISONS:
            for metric in METRICS:
                responses[title][station, metric] = rel_change(
                    metrics[a][metric], metrics[b][metric]
                )

    return responses


# Polar sector plot
def draw_panel(ax, values, title):
    ax.set_aspect("equal")
    ax.axis("off")

    r0, dr = 0.42, 0.70
    gap, side_gap = 34, 1.5
    sector_width = (360 - gap) / len(STATIONS)
    outer = r0 + len(METRICS) * dr

    for i, (station, abbr) in enumerate(STATIONS.items()):
        start = 90 - gap / 2 - i * sector_width
        end = start - sector_width
        angle = np.deg2rad((start + end) / 2)
        ux, uy = np.cos(angle), np.sin(angle)

        for j, metric in enumerate(METRICS):
            r = r0 + (j + 1) * dr
            value = values[station, metric]
            color = CMAP(NORM(np.clip(value, -VLIM, VLIM))) if np.isfinite(value) else "#ebebeb"

            ax.add_patch(Wedge(
                (0, 0), r, end + side_gap / 2, start - side_gap / 2,
                width=dr * 0.98, facecolor=color,
                edgecolor="white", linewidth=1.3
            ))

            if np.isfinite(value) and abs(value) >= NUMBER_THRESHOLD:
                middle = r - dr / 2
                text_color = "white" if abs(value) > WHITE_TEXT_THRESHOLD else "black"
                ax.text(
                    middle * ux, middle * uy, f"{value:.1f}",
                    ha="center", va="center", fontsize=10.5, color=text_color
                )

        # Station labels
        radius = outer + 0.42
        ax.text(radius * ux, radius * uy, abbr,
                ha="center", va="center", fontsize=13, fontweight="bold")

        # Sector boundaries
        for theta in np.deg2rad([start, end]):
            ax.plot(
                [r0 * np.cos(theta), outer * np.cos(theta)],
                [r0 * np.sin(theta), outer * np.sin(theta)],
                color="lightgray", linewidth=0.8
            )

    # Reference rings and metric labels
    for j in range(len(METRICS) + 1):
        ax.add_patch(Circle(
            (0, 0), r0 + j * dr, fill=False, color="lightgray", linewidth=0.9
        ))

    ax.add_patch(Circle(
        (0, 0), r0 - 0.04, facecolor="white", edgecolor="lightgray", linewidth=0.8
    ))

    for j, metric in enumerate(METRICS):
        ax.text(0, r0 + (j + 0.5) * dr, metric,
                ha="center", va="center", fontsize=11, fontweight="bold")

    lim = outer + 0.95
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_title(title, fontsize=14, fontweight="bold", pad=6)


# Save figure
def plot_responses(responses):
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.6))

    for ax, (_, _, title), shift in zip(axes, COMPARISONS, [0, -0.035, -0.060]):
        draw_panel(ax, responses[title], title)
        pos = ax.get_position()
        ax.set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])

    cax = fig.add_axes([0.86, 0.20, 0.010, 0.60])
    sm = mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_label("Relative change (%)", fontsize=12, fontweight="bold")
    cb.set_ticks([-20, -10, 0, 10, 20])
    cb.ax.tick_params(labelsize=11, width=1)

    fig.suptitle(
        "Scenario-specific open polar sector plots of streamflow response metrics",
        fontsize=16, fontweight="bold", y=0.96
    )

    fig.savefig(OUT_FIG, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {OUT_FIG}")


# Main workflow
def main():
    tables = aggregate_station_scenarios()
    plot_responses(calculate_changes(tables))


if __name__ == "__main__":
    main()
