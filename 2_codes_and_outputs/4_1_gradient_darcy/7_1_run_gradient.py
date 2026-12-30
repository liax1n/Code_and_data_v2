"""Estimate annual and seasonal upward hydraulic-gradient proxies from ParFlow.

The diagnostic is the negative finite difference of total hydraulic head
between two soil-layer centres. It is dimensionless and is not a Darcy flux.
Positive values indicate an upward hydraulic driving force; negative values
indicate a downward driving force. No hydraulic conductivity is applied.

Assumptions: hourly pressure-head output (m), uniform layer thicknesses across
columns, and bottom-to-top PFB layer indexing. Relative elevations below the
local land surface are used; the common surface elevation cancels within each
column. Verify that this geometry matches the actual model configuration.
"""

import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from parflow.tools.io import read_pfb


# 1. Configure the simulation, analysis period, and vertical discretisation.
RUN_DIR = Path('./run_1')
OUTPUT_DIR = Path('./7_1_gradient_darcy')
SCENARIO_NAME = 'current_scenario'
PREFIX = 'mao'
START_DATE = datetime(2018, 10, 1)
END_DATE = datetime(2019, 10, 1)  # Exclusive end of the analysis period.
FIRST_STEP = 1  # Output for the first one-hour interval, not an initial state.
OUTPUT_INTERVAL_HOURS = 1

# Specify actual cell thicknesses in metres, ordered from the surface downward.
# These values must match ComputationalGrid.DZ multiplied by dzScale values.
LAYER_THICKNESSES_TOP_DOWN = np.array(
    [0.05, 0.10, 0.15, 0.30, 0.40, 1.00, 20.0, 30.0, 50.0, 98.0]
)
SHALLOW_LAYER_FROM_SURFACE = 2  # One-based soil-layer number.
DEEP_LAYER_FROM_SURFACE = 5

# Optional two-dimensional NPY mask in the original PFB horizontal orientation.
# Positive finite values identify the study area; all other cells are excluded.
# With None, statistics include every cell with finite pressure heads.
MASK_NPY = None


def finite_mean(total, count):
    """Return cellwise means while retaining NaN where no observations exist."""
    result = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


def plot_map(data, title, path, label, symmetric=False):
    """Render the original PFB orientation with increasing Y directed upward."""
    values = data[np.isfinite(data)]
    if values.size == 0:
        print(f'Skipping map without valid cells: {path.name}')
        return
    if symmetric:
        vmax = max(float(np.percentile(np.abs(values), 98)), 1e-12)
        vmin = -vmax
    else:
        vmin, vmax = np.percentile(values, [2, 98])
        if vmin == vmax:
            padding = max(abs(float(vmin)) * 0.01, 1e-6)
            vmin, vmax = vmin - padding, vmax + padding
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, origin='lower', vmin=vmin, vmax=vmax,
                   cmap='RdBu_r' if symmetric else 'viridis')
    fig.colorbar(im, ax=ax, shrink=0.8, label=label)
    ax.set(title=title, xlabel='X grid index', ylabel='Y grid index')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    """Validate inputs, aggregate hourly diagnostics, and export results."""
    if OUTPUT_INTERVAL_HOURS != 1:
        raise ValueError('This analysis requires consecutive hourly outputs.')
    hours = (END_DATE - START_DATE).total_seconds() / 3600
    if hours <= 0 or not hours.is_integer():
        raise ValueError('The analysis period must span a positive whole number of hours.')
    n_steps = int(hours)
    thickness = np.asarray(LAYER_THICKNESSES_TOP_DOWN, dtype=float)
    if thickness.ndim != 1 or not np.all(np.isfinite(thickness) & (thickness > 0)):
        raise ValueError('Layer thicknesses must be finite positive values.')
    nz_expected = thickness.size
    if not 1 <= SHALLOW_LAYER_FROM_SURFACE < DEEP_LAYER_FROM_SURFACE <= nz_expected:
        raise ValueError('Layer numbers must be ordered from shallow to deep.')

    # Derive layer-centre depths and PFB indices from one consistent geometry.
    depths = np.cumsum(thickness) - thickness / 2
    shallow_depth = depths[SHALLOW_LAYER_FROM_SURFACE - 1]
    deep_depth = depths[DEEP_LAYER_FROM_SURFACE - 1]
    shallow_idx = nz_expected - SHALLOW_LAYER_FROM_SURFACE
    deep_idx = nz_expected - DEEP_LAYER_FROM_SURFACE
    z_shallow, z_deep = -shallow_depth, -deep_depth
    separation = z_shallow - z_deep
    tag = f'layer{SHALLOW_LAYER_FROM_SURFACE}_layer{DEEP_LAYER_FROM_SURFACE}'

    # Require every expected timestep; extra outputs outside the period are ignored.
    pattern = re.compile(rf'^{re.escape(PREFIX)}\.out\.press\.(\d+)\.pfb$')
    indexed_files = {}
    for path in RUN_DIR.glob(f'{PREFIX}.out.press.*.pfb'):
        match = pattern.fullmatch(path.name)
        if match:
            step = int(match.group(1))
            if step in indexed_files:
                raise ValueError(f'Duplicate numeric timestep: {step}')
            indexed_files[step] = path
    steps = range(FIRST_STEP, FIRST_STEP + n_steps)
    missing = [step for step in steps if step not in indexed_files]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} hourly outputs; first 20: {missing[:20]}')
    files = [indexed_files[step] for step in steps]
    sample = np.asarray(read_pfb(str(files[0])))
    if sample.ndim != 3 or sample.shape[0] != nz_expected:
        raise ValueError(f'PFB shape {sample.shape} is inconsistent with the configured layers.')
    shape = sample.shape[1:]
    mask = np.ones(shape, dtype=bool)
    if MASK_NPY is not None:
        raw_mask = np.load(MASK_NPY)
        if raw_mask.shape != shape:
            raise ValueError('The study-area mask must match the horizontal PFB shape.')
        mask = np.isfinite(raw_mask) & (raw_mask > 0)
    else:
        print('No study-area mask supplied: all finite cells will be included.')
    if not mask.any():
        raise ValueError('The study-area mask contains no active cells.')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Shallow PFB index: {shallow_idx}; centre depth: {shallow_depth:.3f} m')
    print(f'Deep PFB index: {deep_idx}; centre depth: {deep_depth:.3f} m')
    print(f'Layer-centre separation: {separation:.3f} m; hourly files: {n_steps}')
    periods = ('annual', 'nonflood', 'flood')
    totals = {p: np.zeros(shape, dtype=np.float64) for p in periods}
    counts = {p: np.zeros(shape, dtype=np.int32) for p in periods}
    head_totals = np.zeros((2,) + shape, dtype=np.float64)
    head_counts = np.zeros((2,) + shape, dtype=np.int32)
    hourly_rows = []

    # Accumulate sums and valid counts without retaining the hourly spatial stack.
    for i, path in enumerate(files):
        press = sample if i == 0 else np.asarray(read_pfb(str(path)))
        if press.shape != sample.shape:
            raise ValueError(f'Inconsistent PFB shape in {path.name}: {press.shape}')
        shallow = press[shallow_idx]
        deep = press[deep_idx]
        valid = mask & np.isfinite(shallow) & np.isfinite(deep)
        # Paired validity ensures consistent support for head and gradient means.
        for j, head in enumerate((shallow, deep)):
            head_totals[j] += np.where(valid, head, 0.0)
            head_counts[j] += valid
        # G_up = -(H_shallow - H_deep)/(z_shallow - z_deep), with H = psi + z.
        gradient = -((shallow + z_shallow) - (deep + z_deep)) / separation
        valid &= np.isfinite(gradient)
        interval_start = START_DATE + timedelta(hours=i)
        season = 'flood' if interval_start.month in (7, 8, 9) else 'nonflood'
        for period in ('annual', season):
            totals[period] += np.where(valid, gradient, 0.0)
            counts[period] += valid
        hourly_rows.append((interval_start.isoformat(),
                            float(np.mean(gradient[valid])) if valid.any() else np.nan,
                            int(valid.sum())))
        if (i + 1) % 500 == 0 or i + 1 == n_steps:
            print(f'Processed {i + 1}/{n_steps} hourly files')

    means = {p: finite_mean(totals[p], counts[p]) for p in periods}
    mean_heads = finite_mean(head_totals, head_counts)
    base = OUTPUT_DIR / f'{SCENARIO_NAME}_{tag}'
    # NPY channels contain shallow pressure head (m), deep pressure head (m),
    # and annual upward hydraulic-gradient proxy (dimensionless), respectively.
    np.save(f'{base}_annual_head_gradient_3layers.npy',
            np.stack((mean_heads[0], mean_heads[1], means['annual'])))
    np.save(f'{base}_valid_hour_counts.npy', np.stack([counts[p] for p in periods]))
    for j, (layer, depth) in enumerate(((SHALLOW_LAYER_FROM_SURFACE, shallow_depth),
                                       (DEEP_LAYER_FROM_SURFACE, deep_depth))):
        stem = OUTPUT_DIR / f'{SCENARIO_NAME}_mean_pressure_head_layer{layer}'
        np.savetxt(f'{stem}.csv', mean_heads[j], delimiter=',', fmt='%.8g')
        plot_map(mean_heads[j], f'Annual mean pressure head: layer {layer}, depth {depth:.3f} m',
                 Path(f'{stem}.png'), 'Pressure head (m)')
    for period, field in means.items():
        np.savetxt(f'{base}_{period}_spatial_upward_gradient.csv', field,
                   delimiter=',', fmt='%.8g')
        plot_map(field, f'{period.capitalize()} mean upward hydraulic-gradient proxy',
                 Path(f'{base}_{period}_upward_gradient.png'),
                 'Upward hydraulic-gradient proxy (-)', symmetric=True)

    with open(f'{base}_hourly_regional_gradient.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['interval_start', 'mean_upward_gradient', 'valid_cell_count'])
        writer.writerows(hourly_rows)

    # These extrema describe time-averaged spatial fields, not hourly extremes.
    rows = []
    for period, field in means.items():
        values = field[np.isfinite(field)]
        statistics = (float(values.min()), float(values.max()), float(values.mean())) if values.size else (np.nan,) * 3
        rows.append((period, *statistics, int(values.size)))
    with open(f'{base}_regional_statistics.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['period', 'spatial_min', 'spatial_max', 'spatial_mean', 'valid_cell_count'])
        writer.writerows(rows)
    with open(f'{base}_metadata_and_statistics.txt', 'w', encoding='utf-8') as f:
        f.write('Upward hydraulic-gradient proxy: annual and seasonal diagnostics\n')
        f.write(f'Analysis period: {START_DATE.isoformat()} to {END_DATE.isoformat()} (exclusive)\n')
        f.write('Non-flood season: October-June; flood season: July-September.\n')
        f.write(f'Shallow layer: {SHALLOW_LAYER_FROM_SURFACE}; PFB index: {shallow_idx}; centre depth: {shallow_depth:.3f} m\n')
        f.write(f'Deep layer: {DEEP_LAYER_FROM_SURFACE}; PFB index: {deep_idx}; centre depth: {deep_depth:.3f} m\n')
        f.write('Definition: G_up = -(H_shallow - H_deep)/(z_shallow - z_deep); H = psi + z.\n')
        f.write('Units: pressure head, m; hydraulic gradient, dimensionless.\n')
        f.write('Positive values indicate an upward hydraulic driving force.\n')
        f.write('This finite-difference proxy is not a computed Darcy flux.\n')
        f.write(f'Mask: {MASK_NPY}; arrays retain the original PFB horizontal orientation.\n')
        f.write('NPY head-gradient channels: shallow pressure head, deep pressure head, annual gradient.\n')
        f.write('NPY valid-count channels: annual, nonflood, flood.\n')
        f.write('Statistics refer to spatial extrema and equal-cell means of time-averaged fields.\n')
        for row in rows:
            f.write(f'{row[0]}: min={row[1]:.8g}, max={row[2]:.8g}, mean={row[3]:.8g}, valid_cells={row[4]}\n')
    print(f'Analysis completed. Results written to: {OUTPUT_DIR.resolve()}')


if __name__ == '__main__':
    main()