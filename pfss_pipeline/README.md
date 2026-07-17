# Unified PFSS Pipeline Controller

`pfss_pipeline` is the top-level controller for the three PFSS2 source
pipelines:

- HMI: `hmi_pipeline/run_hmi_pipeline.py`
- GONG: `gong_pipeline/run_gong_pipeline.py`
- HSOS: `hsos_pipeline/run_hsos_full_disk_pipeline.py`

The source-specific scientific code stays in those folders. This package only
coordinates downloads, output folders, logs, and a reproducibility manifest.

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

Level 1 is generated alongside the existing PFSS/VTK path. The PFSS and VTK
stages have not yet been redirected to the Level 1 FITS in this implementation
step.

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
