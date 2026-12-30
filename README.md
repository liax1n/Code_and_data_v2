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

These inputs document selected parts of the ParFlow-CLM configuration, including vegetation conditions for 2000 and 2019. They do not include complete executable configurations for all eight simulations.

### 2. Simulation outputs and processing scripts (`2_codes_and_outputs/`)

The WTD directory contains `S1_WTD_daily.npy` through `S8_WTD_daily.npy`. The ET directory contains `ET_daily_all1.tif` through `ET_daily_all8.tif`. Streamflow outputs include CSV, TXT, and PNG files for Shenmu, Gaojiabao, Zhaoshiyao, Hanjiamao, Hengshan, and Dianshi under each scenario.

### 3. Manuscript analyses and figure reproduction (`3_fig_codes/`)

Each module contains one or more analysis scripts and selected input, intermediate, or output products. The recommended order follows the manuscript's analytical workflow.

Precomputed outputs are retained for inspection and comparison with regenerated results.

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


## Authors and contact

Jiaxin Lei, Beijing Normal University

Email: [jiaxinlei@mail.bnu.edu.cn](mailto:jiaxinlei@mail.bnu.edu.cn)

## License

- **Code:** MIT License, for author-owned code.
- **Author-generated outputs:** Creative Commons Attribution 4.0 International (CC BY 4.0).

Third-party products, observations, and geographic data remain subject to their original licensing and data-sharing conditions. Refer to the original data providers for attribution and reuse requirements. The repository license terms apply only to materials the authors have the right to license; separate license notices should be included with the published archive as applicable.
