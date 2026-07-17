# GONG Pipeline

GONG `mrzqs...fits` files downloaded under `gong/zqs` are already synoptic CEA
magnetic maps. This pipeline therefore skips the optional HMI-GONG
alignment/smoothing/calibration step and sends the selected GONG FITS directly
to the VTK generator.

Pipeline:

```text
downloaded GONG mrzqs FITS
  -> common-grid flux-balanced Level 1 FITS/PNG/QC
  -> photospheric sphere VTP
  -> PFSS magnetic field-line VTP
```

Use an already downloaded CR:

```powershell
python gong_pipeline\run_gong_pipeline.py `
  --cr 2200 `
  --gong_root gong `
  --work_dir gong_pipeline\runs\cr2200
```

Use an explicit GONG FITS:

```powershell
python gong_pipeline\run_gong_pipeline.py `
  --map "gong\zqs\201801\mrzqs180127\mrzqs180127t0714c2200_300.fits" `
  --work_dir gong_pipeline\runs\cr2200_onefile
```

Download first, then run:

```powershell
python gong_pipeline\download_gong_synoptic.py `
  --cr 2200 `
  --out gong

python gong_pipeline\run_gong_pipeline.py `
  --cr 2200 `
  --gong_root gong `
  --download `
  --work_dir gong_pipeline\runs\cr2200
```

Download a CR range:

```powershell
python gong_pipeline\download_gong_synoptic.py `
  --start_cr 2200 `
  --end_cr 2230 `
  --out gong
```

Fast smoke-test example:

```powershell
python gong_pipeline\run_gong_pipeline.py `
  --cr 2200 `
  --gong_root gong `
  --work_dir gong_pipeline\runs\cr2200_smoke `
  --nrho 6 `
  --nseeds 8 `
  --max_steps 300 `
  --seed_mode random
```

Default outputs:

```text
<work_dir>\fits\<selected_gong_file>.fits
<work_dir>\vtk\<selected_gong_file>_true_photosphere_br_sphere_poly.vtp
<work_dir>\vtk\<selected_gong_file>_field_lines_only.vtp
<work_dir>\level1\CR<cr>_GONG_level1_standardized_br.fits
<work_dir>\level1\CR<cr>_GONG_level1_standardized_br_valid_mask.fits
<work_dir>\level1\CR<cr>_GONG_level1_standardized_br.png
<work_dir>\level1\CR<cr>_GONG_level1_standardized_br_qc.json
```

Optional file:

```text
final hmi_gong_titles_english_only.py
```

This file is copied here only as a separate optional HMI-GONG calibration tool.
It is not imported or executed by `run_gong_pipeline.py`.
