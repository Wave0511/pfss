# PFSS2 Pipeline Guide

This repository now contains a unified controller plus three source-specific
PFSS pipelines for data-paper processing.

## Folder Layout

```text
pfss_pipeline/
  Unified command-line controller. It dispatches HMI, GONG, and HSOS runs and
  writes logs plus a manifest.json for reproducibility.

hmi_pipeline/
  HMI hmi.synoptic_mr_polfil_720s download/reference scripts and HMI
  synoptic FITS -> magnetogram PNG -> PFSS/VTK workflow.

gong_pipeline/
  GONG mrzqs synoptic download scripts and GONG synoptic FITS -> PFSS/VTK
  workflow.

hsos_pipeline/
  HSOS raw full-disk downloader and HSOS raw full-disk -> Carrington synoptic
  map -> PFSS/VTK workflow.

odr_pipeline/
  Optional cross-calibration correction workflow. It fits HMI = intercept +
  slope * SOURCE with scipy.odr and writes corrected FITS/diagnostic products.

hsoc_pfss_to_vtk_merged.py
  Shared PFSS/VTK helper used by HMI, GONG, and HSOS pipeline entry points.
```

The unified controller does not duplicate the scientific logic from the three
source pipelines. It calls their existing entry-point scripts and records the
commands in `manifest.json`.

## Run All Three Sources

```powershell
python -m pfss_pipeline.cli run `
  --source all `
  --cr 2200 `
  --out runs\cr2200_standard `
  --hmi-map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits
```

Use `--hmi-map` when a formal local HMI polfil FITS is already available. For a
formal JSOC/Fido HMI download, use `--hmi-download-method fido --hmi-email`.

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
  --source all `
  --cr 2200 `
  --steps download `
  --out runs\cr2200_download_only
```

## Outputs

A unified run writes:

```text
runs/<run_name>/
  manifest.json
  logs/
  downloads/
  outputs/
    hmi/
    gong/
    hsos/
```

Runtime outputs, downloaded data, FITS/VTK/NPY products, and smoke-test folders
are intentionally ignored by Git. Commit source code, configuration examples,
and Markdown documentation only.

## Suggested Commit Scope

Include these paths:

```text
.gitignore
PFSS_PIPELINE_GUIDE.md
pfss_pipeline/
hmi_pipeline/
gong_pipeline/
hsos_pipeline/
odr_pipeline/
hsoc_pfss_to_vtk_merged.py
```

Do not include:

```text
runs/
standard_runs/
test/
*_pipeline/runs/
*.fits
*.npy
*.vtp
```
