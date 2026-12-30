"""Summarise six station CSV files using Bias, Pearson r, Spearman rho, and RSR.

Inputs: exactly six CSV files in ./2_csv_station, each containing 365 data
rows and the columns Day, obs, and sim. The header is not counted as a row.
Periods: annual rows 1-365; user-defined flood-season rows 243-365 inclusive.
All metrics use the same finite observation-simulation pairs within a period.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# 1. Configure input paths, expected station count, and evaluation periods.
INPUT_DIR = Path('./csv_station')
OUTPUT_CSV = Path('./station_metrics_annual_flood.csv')
EXPECTED_STATIONS = 6
EXPECTED_DAYS = 365
PERIODS = [('annual', 1, 365), ('flood', 243, 365)]


def read_station_csv(path):
    """Validate a daily station series without sorting or deleting input rows."""
    # UTF-8 with BOM is common for exported CSV files; GB18030 is a fallback.
    try:
        frame = pd.read_csv(path, encoding='utf-8-sig', skip_blank_lines=False)
    except UnicodeDecodeError:
        frame = pd.read_csv(path, encoding='gb18030', skip_blank_lines=False)
    columns = [str(col).strip().lower() for col in frame.columns]
    if len(set(columns)) != len(columns):
        raise ValueError(f'{path.name}: duplicate column names after normalisation.')
    frame.columns = columns
    required = {'day', 'obs', 'sim'}
    if not required.issubset(frame.columns):
        raise ValueError(f'{path.name}: required columns are Day, obs, and sim; found {columns}.')
    if len(frame) != EXPECTED_DAYS:
        raise ValueError(f'{path.name}: expected {EXPECTED_DAYS} data rows; found {len(frame)}.')
    days = pd.to_numeric(frame['day'], errors='coerce').to_numpy(dtype=float)
    if not np.array_equal(days, np.arange(1, EXPECTED_DAYS + 1)):
        raise ValueError(f'{path.name}: Day must be ordered consecutively from 1 to {EXPECTED_DAYS}.')
    # Missing, nonnumeric, and infinite values are excluded pairwise later.
    frame['obs'] = pd.to_numeric(frame['obs'], errors='coerce')
    frame['sim'] = pd.to_numeric(frame['sim'], errors='coerce')
    return frame


def correlation(x, y):
    """Return Pearson correlation, or NaN for insufficient or constant data."""
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denominator = np.sqrt(np.sum(xc ** 2)) * np.sqrt(np.sum(yc ** 2))
    if denominator == 0:
        return np.nan
    return float(np.clip(np.sum(xc * yc) / denominator, -1.0, 1.0))


def calculate_metrics(obs, sim):
    """Calculate all four metrics on a common set of finite paired values."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[valid], sim[valid]
    n = len(obs)
    result = {
        'n_valid': n,
        'n_excluded': int(valid.size - n),
        'Bias': np.nan,
        'Pearson_r': np.nan,
        'Spearman_rho': np.nan,
        'RSR': np.nan,
    }
    if n == 0:
        return result

    # Positive Bias indicates overestimation; negative Bias indicates underestimation.
    result['Bias'] = float(np.mean(sim - obs))
    result['Pearson_r'] = correlation(sim, obs)

    # Rank within the selected period after pairwise filtering; ties use average ranks.
    sim_ranks = pd.Series(sim).rank(method='average').to_numpy()
    obs_ranks = pd.Series(obs).rank(method='average').to_numpy()
    result['Spearman_rho'] = correlation(sim_ranks, obs_ranks)

    # Use the specified sum-of-squares definition, without mixing SD conventions.
    # RSR = sqrt(sum((sim - obs)^2) / sum((obs - mean(obs))^2)).
    # This equals RMSE / SD_obs when SD_obs is computed with ddof=0.
    denominator = np.sum((obs - np.mean(obs)) ** 2)
    if n >= 2 and not np.all(obs == obs[0]) and denominator > 0:
        result['RSR'] = float(np.sqrt(np.sum((sim - obs) ** 2) / denominator))
    return result


def main():
    """Evaluate both periods for each station and save one combined table."""
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f'Input directory not found: {INPUT_DIR.resolve()}')
    files = sorted(
        (path for path in INPUT_DIR.iterdir()
         if path.is_file() and path.suffix.lower() == '.csv'),
        key=lambda path: path.name.lower()
    )
    if len(files) != EXPECTED_STATIONS:
        raise ValueError(f'Expected {EXPECTED_STATIONS} station CSV files; found {len(files)} in {INPUT_DIR}.')
    for period, first, last in PERIODS:
        if not 1 <= first <= last <= EXPECTED_DAYS:
            raise ValueError(f'Invalid row bounds for {period}: {first}-{last}.')

    rows = []
    for path in files:
        frame = read_station_csv(path)
        for period, first, last in PERIODS:
            # iloc uses a zero-based start and an exclusive stop: 243-365 -> [242:365].
            selected = frame.iloc[first - 1:last]
            metrics = calculate_metrics(selected['obs'], selected['sim'])
            rows.append({
                'station': path.stem,
                'period': period,
                'start_day': first,
                'end_day': last,
                'n_total': len(selected),
                **metrics,
            })
            print(f'{path.stem} / {period}: {metrics["n_valid"]}/{len(selected)} valid pairs')

    # Validate all station inputs before writing the combined output file.
    summary = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig',
                   float_format='%.8f', na_rep='NaN')
    print(f'\nSaved {len(summary)} station-period rows to: {OUTPUT_CSV.resolve()}')
    print('Bias retains the input flow unit; r, rho, and RSR are dimensionless.')
    print('NaN denotes an undefined metric, including correlation for constant series')
    print('and RSR when the observations have zero variance.')


if __name__ == '__main__':
    main()
