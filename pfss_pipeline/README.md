# Unified PFSS Pipeline Controller

For the current CR2200/CR2284 manuscript workflow, environment setup, and the
code-to-method mapping, start with the [repository README](../README.md).
The corresponding input-path template is `configs/cr2200_cr2284.json`.

## Selected Field-line Workflow (2026-10-22)

For the selected shared-low-order six-panel field-line result, use
`python run_fieldlines.py` from the repository root, or
`python -m pfss_pipeline.cli fieldlines`. This defaults to shared l=1..3
constraints and matched tracing. See [FIELDLINE_WORKFLOW.md](../FIELDLINE_WORKFLOW.md)
for inputs, provenance, VTP files and limitations. The `run`, `batch` and
`products` commands below retain their independent publication-chain behavior;
they do not silently switch to the constrained experiment.

`pfss_pipeline` is the top-level controller for the three PFSS2 source
pipelines:

- HMI: `hmi_pipeline/run_hmi_pipeline.py`
- GONG: `gong_pipeline/run_gong_pipeline.py`
- HSOS: `hsos_pipeline/run_hsos_full_disk_pipeline.py`

The source-specific ingestion and Level 1 code stays in those folders. The
controller coordinates downloads, output folders, logs, a reproducibility
manifest, and the formal publication-product chain.

The shared `pfss_pipeline.level1` module also writes the formal Level 1 product
for every source: a 360 x 720 Carrington CEA, conservative-remapped,
flux-balanced radial-field FITS plus its validity mask, PNG preview, and QC
JSON. Set another common grid with `--level1-nlat` and `--level1-nlon`.

## Run All Sources

```powershell
python -m pfss_pipeline.cli run `
  --source all `
  --cr 2200 `
  --out runs\cr2200_standard `
  --hmi-map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits
```

Outputs are organized as:

```text
runs/cr2200_standard/
  manifest.json
  logs/
  downloads/
    hmi/
    gong/
    hsos_full_disk/
  outputs/
    hmi/
      level1/
    gong/
      level1/
    hsos/
      level1/
```

The default main chain is now:

```text
source data -> Level 1 FITS -> Level 2 PFSS -> Level 3 VTP -> Level 4 diagnostics
```

Source-specific scripts are used only through Level 1. The controller then
reads those Level 1 FITS files with `pfss_pipeline.products.runner` and writes
the formal products under `publication/`. The historical source-specific
PFSS/VTK exporters can be run for compatibility with
`--legacy-direct-products`, but their outputs are not publication products.

## Run One Source

```powershell
python -m pfss_pipeline.cli run `
  --source hmi `
  --cr 2200 `
  --out runs\cr2200_hmi `
  --hmi-map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits
```

```powershell
python -m pfss_pipeline.cli run `
  --source gong `
  --cr 2200 `
  --out runs\cr2200_gong
```

```powershell
python -m pfss_pipeline.cli run `
  --source hsos `
  --cr 2200 `
  --out runs\cr2200_hsos `
  --hmi-map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits
```

## Download Only

```powershell
python -m pfss_pipeline.cli run `
  --source gong `
  --cr 2200 `
  --steps download `
  --out runs\cr2200_gong_download_only
```

## Formal HMI Download

Formal HMI polfil downloads should use JSOC/Fido:

```powershell
python -m pfss_pipeline.cli run `
  --source hmi `
  --cr 2200 `
  --steps download,run `
  --hmi-download-method fido `
  --hmi-email you@example.com `
  --out runs\cr2200_hmi
```

If you already have a local HMI polfil FITS, prefer `--hmi-map`.

## Dual-rotation publication figures

After the six Level 1 FITS products have been generated, build the shared-scale
2 x 3 magnetogram figure and the cross-instrument ODR figures with:

```powershell
python -m pfss_pipeline.publication_figures `
  --rotation 2144 <CR2144-HMI-L1.fits> <CR2144-GONG-L1.fits> <CR2144-HSOS-L1.fits> `
  --rotation 2200 <CR2200-HMI-L1.fits> <CR2200-GONG-L1.fits> <CR2200-HSOS-L1.fits> `
  --out runs\publication_figures\cr2144_cr2200
```

The Level 1 panels are not smoothed and use one shared color scale. ODR uses
2 x 2 Level 1 cell averages within +/-60 degrees latitude, clips both axes at
25 G, and applies no hidden flip or longitude roll. The output manifest records
the input hashes, validity fractions, fit parameters, and figure filenames.

## Formal Level 4 neutral-line products

Every source run samples the native PFSS radial field at 1.0, 1.25, 1.5, 2.0,
and 2.5 solar radii. A one-cell normalized Gaussian filter is used only for
zero-contour extraction; it does not alter the released Level 1 boundary or
the sampled Level 4 field arrays. Each source writes:

```text
CR####_<SOURCE>_level4_neutral_line_fields.fits
CR####_<SOURCE>_level4_neutral_line_coordinates.csv
CR####_<SOURCE>_level4_neutral_lines.png
CR####_<SOURCE>_level4_neutral_lines_qc.json
```

The 1.0 solar-radius contour is the photospheric PIL, the intermediate
contours are height-dependent neutral lines, and the 2.5 solar-radius contour
is a geometric proxy for the base of the heliospheric current sheet. PFSS is
current-free, so these products are not measurements of coronal current
density or physical current sheets.

## Reproduce the dual-rotation benchmark

The publication benchmark runs CR2144 and CR2200 sequentially with identical
model settings and records hardware plus per-stage timings:

```powershell
python -m pfss_pipeline.cli batch `
  --config pfss_pipeline\configs\dual_rotation_publication.json
```

The batch output contains `dual_rotation_timing.csv` and
`dual_rotation_timing.json`. Network transfer time is reported only when a
download command actually runs. Runs based on existing formal archive files
record input validation and processing time separately, avoiding a misleading
network benchmark.

Build the compact two-rotation, five-height HMI figure used in the paper from
the formal Level 4 FITS and coordinate tables with:

```powershell
python -m pfss_pipeline.neutral_line_figures `
  --rotation <CR2144-fields.fits> <CR2144-coordinates.csv> `
  --rotation <CR2200-fields.fits> <CR2200-coordinates.csv> `
  --out dual_rotation_HMI_level4_neutral_lines_2x5.png
```

The two rows use a shared symmetric color scale at each radius, and all black
curves are read from the released coordinate tables rather than redrawn from
display pixels.
