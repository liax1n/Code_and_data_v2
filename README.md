# ParFlow-CLM model data and analysis codes for the Mu Us Sandy Land

## Overview

This repository contains selected model inputs, processing scripts, simulation outputs, analysis datasets, and figures associated with the study **“Disentangling Non-Additive Groundwater Responses to Overlapping Human Activities: A Factorial Simulation and Spatial Attribution Framework”**. The study investigates groundwater and associated land-surface hydrological responses to vegetation restoration, agricultural irrigation, and coal mining in the Mu Us Sandy Land, northern China.

The workflow combines a regional ParFlow-CLM model at approximately 1 km resolution with eight scenarios in a full factorial design. It examines activity-specific hydrological responses, their associated ecohydrological processes, departures from linear additivity, main and interaction effects, background dependence, and spatially differentiated groundwater-response classes. The target hydrological year is 1 October 2018–30 September 2019 (365 days).

The archive provides model input fields, processed simulation outputs, and scripts and intermediate products supporting the manuscript analyses. It is intended to support post-processing and figure reproduction rather than to serve as a complete, standalone model rerun package. The meteorological forcing files, complete scenario execution configurations, and raw ParFlow-CLM time series are not identified in the archive inventory.

## Study area and model grid

The study domain extends from 107.3–110.6° E and 37.4–39.4° N. The model contains 330 × 200 horizontal grid cells and 10 vertical layers. The geographic display grid has a spacing of 0.01°, corresponding approximately to the nominal 1 km model resolution. The exact numerical grid spacing, vertical layer thicknesses, coordinate reference system, and array orientation should be determined from the model configuration and processing scripts. NumPy arrays do not inherently contain geographic referencing information.

## Repository structure

The archive is named `9_upload_20261229`. The directory names below follow the supplied inventory. Repeated scenario files, station folders, shapefile sidecars, and individual output files are grouped for readability.

```text
9_upload_20261229/
├── 1_input_data/
│   ├── clm_input/                     # CLM input and vegetation parameter files
│   ├── forcings/                      # Meteorological forcing documentation
│   └── pfb_files/                     # ParFlow spatial fields and conversion scripts
│
├── 2_codes_and_outputs/
│   ├── 1_WTD_daily/                   # Daily WTD arrays for S1–S8
│   ├── 2_q_new/                       # Six-station streamflow for S1–S8
│   ├── 3_ET/                          # Processed ET GeoTIFFs for S1–S8
│   ├── 4_1_gradient_darcy/            # Upward hydraulic gradient diagnostics, S1–S3
│   ├── 4_2_rootzone_water_availability/ # Root-zone water availability, S1–S3
│   ├── 4_3_veg_trans_mmday/           # Vegetation transpiration, S1–S3
│   ├── 4_4_sh/                        # Sensible heat flux arrays, S1–S8
│   └── 4_5_lh/                        # Latent heat flux arrays, S1–S8
│
├── 3_fig_codes/
│   ├── WTD_validation/               # WTD evaluation and gridded product comparison
│   ├── ET_validation/                # ET evaluation against TSEB-SM and GLASS
│   ├── q_validation/                 # Streamflow evaluation and rainfall comparison
│   ├── WTD_response/                 # Spatial WTD responses
│   ├── q_response/                   # Streamflow responses
│   ├── ET-WTD/                       # Coupled ET–WTD responses and process diagnostics
│   ├── WTD_coal/                     # Mining-related WTD hotspots and cross-sections
│   ├── Nonlinear/                    # Three-factor additivity and nonlinear residuals
│   └── Nonlinear2/                   # Factorial attribution and response classification
│
├── upload_mus_files.py               # File transfer and archive restoration helper
└── upload_mus_files.cmd              # Windows launcher for the transfer helper
```

The supplied local inventory lists 754 files in 172 directories, totaling approximately 5.259 GiB. These include intermediate and final outputs, repeated data products, and auxiliary files. These counts describe the inventory before this README was added; they do not establish that every file has been uploaded or that all analyses have been rerun successfully.

### 1. Model inputs (`1_input_data/`)

| Directory | Contents |
| --- | --- |
| `clm_input/` | `drv_clmin_2004.dat`, `drv_clmin_2019.dat`, `drv_vegm.alluv2000.dat`, `drv_vegm.alluv2019.dat`, and `drv_vegp.dat`. |
| `forcings/` | `Readme.txt`, which documents the meteorological forcing files. The forcing arrays themselves are not listed. |
| `pfb_files/` | Depth to bedrock (DTB), subsurface indicator fields, Manning's roughness, porosity, permeability, and x/y surface slopes. Includes `sa2pfb.sh` and `sa2pfb.tcl` for format conversion. |

These inputs document selected parts of the ParFlow-CLM configuration, including vegetation conditions for 2000 and 2019. They do not include complete executable configurations for all eight simulations.

### 2. Simulation outputs and processing scripts (`2_codes_and_outputs/`)

| Hydro(eco)logical variable | Directory | Scenario coverage | Main processing script |
| --- | --- | --- | --- |
| Water table depth (WTD) | `1_WTD_daily/` | S1–S8 | `run_WTD.py` |
| Streamflow (Q) | `2_q_new/` | S1–S8, six stations | Six station-specific Tcl scripts, `all_Calcul_q_new.sh`, `hour2day_new.py` |
| Evapotranspiration (ET) | `3_ET/` | S1–S8 | `run_ET.py` |
| Upward hydraulic gradient proxy | `4_1_gradient_darcy/` | S1–S3 | `7_1_run_gradient.py` |
| Root-zone water availability (0–1 m) | `4_2_rootzone_water_availability/` | S1–S3 | `7_2_rootzone_water_availability.py` |
| Vegetation transpiration | `4_3_veg_trans_mmday/` | S1–S3 | `7_3_run_evap.py` |
| Sensible heat flux | `4_4_sh/` | S1–S8 | `7_4_run_sh.py` |
| Latent heat flux | `4_5_lh/` | S1–S8 | `7_5_run_lh.py` |

The WTD directory contains `S1_WTD_daily.npy` through `S8_WTD_daily.npy`. The ET directory contains `ET_daily_all1.tif` through `ET_daily_all8.tif`. Streamflow outputs include CSV, TXT, and PNG files for Shenmu, Gaojiabao, Zhaoshiyao, Hanjiamao, Hengshan, and Dianshi under each scenario.

The diagnostic directories contain selected annual, flood-season, and non-flood-season spatial products and regional statistics, together with daily or annual arrays where listed. These are used to examine processes associated with the vegetation restoration and irrigation responses. The archived outputs should be used when the original model time series required by the processing scripts are unavailable.

### 3. Manuscript analyses and figure reproduction (`3_fig_codes/`)

Each module contains one or more analysis scripts and selected input, intermediate, or output products. The recommended order follows the manuscript's analytical workflow.

| Analysis | Directory | Main script(s) |
| --- | --- | --- |
| WTD evaluation | `WTD_validation/` | `1_WTD_add_GWL.py`; `1_WTD_output_quchu_0_English.py` |
| ET evaluation | `ET_validation/` | `1_ET_diff_diff.py` |
| Streamflow evaluation | `q_validation/` | `APCP_q_Eng.py`; `station_streamflow_metrics.py` |
| Spatial WTD responses | `WTD_response/` | `5_WTD_difference.py` |
| Streamflow responses | `q_response/` | `streamflow.py` |
| Coupled ET–WTD responses and process diagnostics | `ET-WTD/` | `deltaET_deltaWTD_Eng.py`; `violin_Eng.py` |
| Mining-related WTD responses and spatial clustering | `WTD_coal/` | `mining_hotspot_Eng.py`; `mining_WTD_cross_sections_Eng.py` |
| Three-factor additivity analysis | `Nonlinear/` | `final_multi_complete_Eng.py` |
| Factorial effects, sensitivity analyses, and groundwater-response classification | `Nonlinear2/` | `RC_with_groundwater_responseEng.py` |

The main archived analysis products include:

- **Model evaluation:** GWs_cn_1km groundwater products, TSEB-SM and GLASS ET products, station CSV files, and selected evaluation figures and statistics.
- **Coupled ET–WTD responses:** vegetation restoration and irrigation response distributions, driver grids, annual and seasonal diagnostic tables, and quadrant and violin plot products.
- **Mining responses:** WTD changes (S4 − S1), Getis–Ord Gi* hotspot products, mining hotspot summaries, and groundwater-elevation cross-sections at 15 selected locations.
- **Additivity:** combined responses, linear reconstructions, and nonlinear residuals for WTD, ET, and Q, with summary statistics under `Nonlinear/Figure_4_4_2_full_three_factor3/`.
- **Factorial attribution:** standard main and interaction effects, conditional responses, effect shares, interaction-omission RMS, metric sensitivity, and spatial reweighting diagnostics under `Nonlinear2/RC/`.
- **Groundwater-response classification:** classification rasters, area statistics, context indicators, and Figure 16 products under `Nonlinear2/RC/4_4_2_results_standard/groundwater_response_classification/`.

Precomputed outputs are retained for inspection and comparison with regenerated results.

## Scenario design and interpretation

The three factors are vegetation restoration (A), agricultural irrigation (B), and coal mining (C). A = 0 denotes pre-restoration vegetation conditions; A = 1 denotes post-restoration conditions. B and C indicate the absence (0) or presence (1) of irrigation and mining, respectively. All eight scenarios use the same target hydrological year.

| Scenario | Factor combination (A, B, C) | Vegetation | Irrigation | Coal mining |
| --- | --- | --- | --- | --- |
| S1 | (1, 0, 0) | Post-restoration | Off | Off |
| S2 | (0, 0, 0) | Pre-restoration | Off | Off |
| S3 | (1, 1, 0) | Post-restoration | On | Off |
| S4 | (1, 0, 1) | Post-restoration | Off | On |
| S5 | (0, 1, 0) | Pre-restoration | On | Off |
| S6 | (0, 0, 1) | Pre-restoration | Off | On |
| S7 | (0, 1, 1) | Pre-restoration | On | On |
| S8 | (1, 1, 1) | Post-restoration | On | On |

### Analysis definitions

The activity-specific contrasts used to examine hydrological responses under specified backgrounds are:

- Vegetation restoration: S1 − S2.
- Agricultural irrigation: S3 − S1.
- Coal mining: S4 − S1.

For the complete three-factor additivity analysis, all three first-order responses are defined relative to the common reference S2:

```text
Combined response   = S8 - S2
Linear response     = (S1 - S2) + (S5 - S2) + (S6 - S2)
Nonlinear residual  = Combined response - Linear response
```

Standard factorial effects are calculated across all eight scenarios using a common two-level effect scale. The three main effects (A, B, C), three two-factor interactions (AB, AC, BC), and three-factor interaction (ABC) are distinct from individual conditional contrasts and the baseline-referenced nonlinear residual. Absolute-magnitude shares describe effect magnitudes, not signed net contributions to the combined response.

Positive WTD changes indicate deeper groundwater (drawdown); negative WTD changes indicate shallower groundwater. Groundwater elevation is calculated as DEM minus WTD, so its change has the opposite sign to the WTD change at a fixed DEM.

## Main file formats

| Format | Description |
| --- | --- |
| `.py` | Python processing, analysis, plotting, or transfer scripts |
| `.tcl`, `.sh` | ParFlow/PFTools scripts and Linux/HPC shell processing scripts |
| `.cmd` | Windows command-line launcher |
| `.pfb`, `.sa` | ParFlow binary and simple ASCII spatial fields |
| `.dat` | CLM inputs and parameter files |
| `.npy` | NumPy arrays |
| `.tif` | GeoTIFF spatial products |
| `.shp` and sidecars | Vector boundaries and geographic features |
| `.csv`, `.xlsx` | Gridded fields, station series, and statistical tables |
| `.json`, `.txt` | Statistical summaries, audit records, and documentation |
| `.png`, `.pdf` | Station plots, manuscript figures, and other visual outputs |
| `.m`, `.mxd` | Auxiliary MATLAB script and ArcMap project |

Auxiliary IDE configuration files are not required for scientific analysis.

## Software requirements

The original workflow documentation reports the following software versions:

- ParFlow **v3.13.0** with its integrated CLM land-surface module;
- Python **3.12.4**;
- NumPy **1.26.4**;
- pandas **2.2.2**;
- Matplotlib **3.8.4**;
- Tcl/Tk and ParFlow PFTools.

Python analysis scripts also use packages such as SciPy, rasterio, GeoPandas, Shapely, and pyproj. Spatial statistics may require libpysal and esda; Excel exports may require openpyxl. The MATLAB and ArcMap files are auxiliary and require their respective software if used. GDAL/PROJ must be configured consistently with the geospatial Python environment.

The versions listed above are taken from the original workflow documentation and have not been verified against an environment lock file. A complete dependency lock file is not identified in the inventory.

## Data access and archive restoration

Large files are distributed as GitHub Release assets rather than normal Git-tracked files. After the release is published, or when access to a draft is authorized, use the release listing and the accompanying `MUS_file_manifest.json` to locate individual files. The manifest records their original relative paths, unique asset names, sizes, and SHA-256 checksums.

Download the archive restoration script and run it using Python 3.9 or later with GitHub CLI installed. For the release-tag prefix used in this archive, the following example downloads the helper and restores the original directory tree:

```bash
gh release download v1.0-files-001 --repo liax1n/MUS_ParFlow_CLM_Data --pattern "*-upload_mus_files.py" --output upload_mus_files.py
python upload_mus_files.py restore --destination ./restored_data
```

For a private repository, authenticate first with `gh auth login`. The script restores files to the original hierarchy and verifies their checksums. A normal `git clone` alone does not download Release assets. Keep the restored directory structure intact so that relative paths in the analysis scripts remain usable.

## Reproducibility notes

1. **Model reruns.** The archive provides selected model inputs, processed scenario outputs, and analysis products. Full numerical reruns additionally require the original meteorological forcings, complete scenario configurations, spin-up/restart files, and raw model outputs, as applicable. The presence of a processing script does not imply that every raw input required by it is archived.

2. **Data availability and formats.** Daily WTD arrays and processed ET GeoTIFFs are provided. Daily ET NumPy arrays are not identified in this inventory; scripts requiring them may need additional data or an explicitly verified compatible input. The inventory does not list the original WTD observation table `observation_2019.csv`; the well-observation evaluation cannot be assumed to be fully reproducible from the archived grid index and gridded groundwater products alone.

3. **Relative paths.** Run each script from its intended working directory. Some scripts may refer to earlier directory names or workstation/HPC-specific paths. Update the path settings to the archived locations without changing the underlying analysis definitions. For example, mining-site coordinates are listed under `3_fig_codes/ET-WTD/0_driver_csv/mine_production_selected_data.csv`; scripts expecting a copy elsewhere should be pointed to that actual file. Likewise, derived Q contrast tables under `Nonlinear/` should not be assumed to replace an original required input table without checking the relevant columns and units.

4. **Spatial and temporal consistency.** Verify CRS, raster extent, grid dimensions, pixel alignment, row orientation, missing-value conventions, scenario ordering, temporal aggregation, and variable units before rerunning analyses. Use the intended Mu Us boundary and common valid-data mask for regional attribution. For mining hotspot classification, confirm that the Gi* significance raster encoding and alignment match the script settings. A generic p-value raster alone does not distinguish hot spots from cold spots.

5. **Statistical reproducibility.** Preserve the factorial effect scale, masking, thresholds, and random seeds used in the analysis scripts. Where optional spatial-statistics dependencies are unavailable, do not treat an alternative diagnostic as equivalent to the intended statistical test.

6. **Verification scope.** This README was prepared from the supplied file inventory and workflow documentation. File contents, variable dimensions, software versions, and complete end-to-end execution have not all been independently verified. Shell and Tcl scripts should retain LF line endings under Linux/HPC environments.

## Authors and contact

Jiaxin Lei, Beijing Normal University

Email: [jiaxinlei@mail.bnu.edu.cn](mailto:jiaxinlei@mail.bnu.edu.cn)

## License

- **Code:** MIT License, for author-owned code.
- **Author-generated outputs:** Creative Commons Attribution 4.0 International (CC BY 4.0).

Third-party products, observations, and geographic data remain subject to their original licensing and data-sharing conditions. Refer to the original data providers for attribution and reuse requirements. The repository license terms apply only to materials the authors have the right to license; separate license notices should be included with the published archive as applicable.
