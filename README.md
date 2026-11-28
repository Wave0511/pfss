# Multi-source Synoptic Maps and PFSS Modeling

## License

Original code in this repository is available under the [MIT License](LICENSE),
copyright (c) 2026 Wave0511. Third-party components retain their respective
licenses. Observational data remain subject to their providers' terms.

This repository brings together the processing of HMI, GONG, and SMAT
photospheric magnetic maps, the preparation of common model boundaries, PFSS
extrapolation, and three-dimensional field-line export. The current manuscript
studies Carrington rotations **CR2200 and CR2284**.

The code uses `hsos` / `HSOS` in directory names, command-line options, and some
output metadata for the SMAT observations from Huairou Solar Observing Station.

## Workflow

```text
HMI synoptic map ------+
GONG synoptic map -----+--> common CEA grid --> gap filling and flux balance
SMAT daily images ----+                              |
  selection, coordinates, radial-field conversion,   v
  weighted assembly and longitude registration     independent PFSS solutions
                                                     |
                                                     v
                                  source-surface maps and field-line tracing
                                                     |
                                                     v
                                      FITS, HDF5, VTP and processing records
```

Magnetogram comparisons and ODR fits describe cross-source differences. The
independent PFSS workflow uses each source's own prepared boundary; ODR-scaled
maps are separate analysis outputs.

## Code map

| Path | Role |
|---|---|
| `pfss_pipeline/cli.py` | Unified commands for source processing, batch runs, and the optional field-line experiment. |
| `pfss_pipeline/batch.py`, `runner.py`, `sources/` | Coordinate source-specific steps and save logs, timings, and manifests. |
| `hmi_pipeline/` | Acquire and prepare HMI synoptic maps. |
| `gong_pipeline/` | Acquire and prepare GONG synoptic maps. |
| `hsos_pipeline/download_hsos_full_disk_magnetogram.py` | Acquire SMAT full-disk observations. |
| `hsos_pipeline/run_hsos_full_disk_pipeline.py` | Prepare raw frames and run SMAT synoptic-map reconstruction. |
| `hsos_pipeline/final hsos_hmi_titles_english_only_uniform_panels.py` | Coordinate transforms, radial-field conversion, weighted assembly, geometry search, registration, and associated diagnostics. |
| `pfss_pipeline/level1.py` | Conservative CEA remapping, missing-region filling, flux balance, validity masks, and FITS metadata. |
| `pfss_pipeline/products/common.py`, `runner.py`, `level2.py` | PFSS solving, native-grid magnetic-field storage, and source-surface maps. |
| `pfss_pipeline/products/level3.py` | Seed selection, tracing, surface meshes, and VTP export. |
| `hsoc_pfss_to_vtk_merged.py` | Shared field-line classification and VTP conversion; still imported by the main workflow. |
| `pfss_pipeline/publication_figures.py` | Standardized-map comparisons, block-averaged ODR fits, scatter plots, and residual maps. |
| `pfss_pipeline/products/level4.py`, `neutral_lines.py` | Additional quality and multi-height neutral-line diagnostics. |
| `odr_pipeline/` | Historical standalone ODR calibration tools. |
| `tests/` | Automated checks for boundary preparation, source handling, exports, and the optional experiment. |

## Environment

Use Python 3.10. `requirements.txt` specifies the principal dependencies,
including SunPy 5.1.5 to satisfy PFSSPy 1.2.0's SunPy requirement. These are
direct-dependency pins, rather than a complete platform-specific environment lock.

```bash
conda create -n pfss-paper python=3.10 pip
conda activate pfss-paper
python -m pip install -r requirements.txt
```

`streamtracer` supplies the Fortran tracing backend. Installation from source
may require a suitable compiler if a wheel is unavailable for your platform.
ParaView can be used separately to inspect the exported VTP files.

## Run CR2200 and CR2284

Run commands from the repository root. The configuration
[`pfss_pipeline/configs/cr2200_cr2284.json`](pfss_pipeline/configs/cr2200_cr2284.json)
is an **input-path template** for the independent workflow. Replace its example
paths with your local observations before running it.

```text
data/
  CR2200/
    hmi.fits
    gong.fits
    smat_daily/       # selected original full-disk FITS observations
  CR2284/
    hmi.fits
    gong.fits
    smat_daily/
```

Supply HMI radial-field synoptic maps, GONG synoptic maps, and the selected SMAT
daily observations for each rotation. The reconstruction entry point reads the
files supplied in `smat_daily/`; prepare the intended daily selection before
running it. Raw observations and generated scientific files are distributed
separately from the source code.

```bash
python -m pfss_pipeline.cli batch --config pfss_pipeline/configs/cr2200_cr2284.json
```

Relative input paths in this batch configuration are resolved from the
repository root. The output directory defaults to
`runs/paper_cr2200_cr2284`; set a new output directory for a new calculation:

```bash
python -m pfss_pipeline.cli batch --config pfss_pipeline/configs/cr2200_cr2284.json --out runs/paper_new_run
```

The template explicitly selects `hsos_input: full-disk`, geometry-search mode,
and the `raw` reconstructed map for boundary preparation. The generic `run`
command otherwise defaults to the separate official-HSOS-synoptic input route.
The reconstruction code also contains smoothing and calibrated-map diagnostics;
`hsos_product: raw` selects the unscaled reconstruction for the independent model.

| Model setting | Independent workflow |
|---|---|
| Boundary grid | 360 sine-latitude cells x 720 longitude cells |
| Radial cells | 40 |
| Source-surface radius | 2.5 solar radii |
| Seeds per case | 1200 |
| Seed distribution | 60% uniform in longitude and sine latitude; 40% field-weighted |
| Random seed | 2026 |
| Maximum tracing steps | 6000 |

The older `dual_rotation_publication.json` remains a historical CR2144/CR2200
configuration with local archive paths. Use the CR2200/CR2284 template above for
the current manuscript's rotation pair.

## Outputs

For each rotation, the batch run writes source logs and a manifest. Source
folders under `outputs/` contain the standardized photospheric FITS maps,
validity masks, previews, and boundary-processing records. The `publication/`
folder contains the subsequent model outputs:

| Stage | Files |
|---|---|
| Level 1 | Standardized photospheric FITS, validity mask, PNG preview, and QC JSON. |
| Level 2 | Native PFSS magnetic-field components and coordinates in HDF5, source-surface FITS, and QC JSON. |
| Level 3 | Photosphere, source-surface, and field-line VTP files; seed table and tracing records. |
| Level 4 | Additional flux, topology, cross-source, and neutral-line diagnostics. |

The batch root also stores JSON/CSV timing reports. The output levels describe
the repository's capabilities; the manuscript's release inventory determines
which files accompany the paper.

## Manuscript comparison figures

The manuscript's correlation, RMSD, and ODR results use a 1440 x 3600
coregistered comparison grid with common Gaussian smoothing and 8 x 10 blocks
for ODR. The corresponding full-resolution analysis branch has not yet been
integrated into this repository.

`pfss_pipeline/publication_figures.py` instead reads unsmoothed 360 x 720 Level 1
maps and uses 2 x 2 blocks by default. Both yield a 180 x 360 block grid, but
their input resolution and smoothing differ. This script generates repository
diagnostics; it does not reproduce the manuscript's numerical tables exactly.
Its default fit has no field-strength cut, and plot-axis limits affect display
only. See [the processing-chain notes](pfss_pipeline/MAIN_PRODUCT_CHAIN.md).

## Optional shared-low-order experiment

`run_fieldlines.py` is a separate experiment for CR2200 and CR2284. It fills
SMAT gaps with fitted donor fields and replaces each source's spherical-harmonic
components of degree 1 through 3 with the mean HMI/GONG components. It uses
1200 Fibonacci seeds and a 12000-step integration limit.

Provide the six canonical input FITS maps and selection records described in
[`FIELDLINE_WORKFLOW.md`](FIELDLINE_WORKFLOW.md), or edit
`pfss_pipeline/configs/shared_loworder_cr2200_cr2284.json` to point to those files.
The default locations are `runs/fieldline_inputs/CR2200/` and
`runs/fieldline_inputs/CR2284/`, each containing `HMI.fits`, `GONG.fits`, and
`SMAT_observed.fits`. Paths in this experiment's configuration are resolved
relative to the configuration file's directory.

```bash
python run_fieldlines.py --no-render
```

This experiment is useful for studying the effect of a common large-scale
boundary constraint. Its `--mode independent` control retains the experiment's
gap filling and tracing prescription. The manuscript's independent workflow is
the `run` / `batch` route documented above. The experimental numerical kernel
requires `pfsspy==1.2.0` and runs sequentially.

## Checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python -m pfss_pipeline.cli --help
python run_fieldlines.py --help
```

The automated tests use small synthetic cases. Running all six observational
cases additionally requires the corresponding source observations. This source
release does not bundle the original FITS archives or the generated magnetic
field files.

On 2026-11-27, all 25 tests passed on Windows with Python 3.10, SunPy 5.1.5,
and PFSSPy 1.2.0, including a small end-to-end PFSS/export calculation. Both
command-line help entry points and both rotation configurations were checked.
Validation used a separate virtual environment sharing the existing scientific
packages, with SunPy and DRMS installed locally in that environment. A complete
six-case observational rerun and a clean-machine installation were not part of
this source update.
