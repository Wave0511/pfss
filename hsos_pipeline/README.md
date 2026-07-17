# HSOS Pipeline

This folder contains HSOS download helpers and a direct HSOS synoptic-FITS to
VTK pipeline.

Important:

```text
Use this direct pipeline only when the downloaded HSOS file is already a
2D synoptic / CEA magnetic map.
```

If the HSOS file is still a raw full-disk frame, it still needs composition or
calibration first. The optional `final hsos_hmi_titles_english_only_uniform_panels.py`
script is copied here for that separate purpose, but it is not imported or run
by `run_hsos_pipeline.py`.

Pipeline:

```text
raw HSOS full-disk FITS
  -> HSOS Carrington synoptic Br CEA FITS
  -> common-grid flux-balanced Level 1 FITS/PNG/QC
  -> photospheric sphere VTP
  -> PFSS magnetic field-line VTP
```

The direct synoptic-FITS route is also available:

```text
downloaded HSOS synoptic FITS
  -> photospheric sphere VTP
  -> PFSS magnetic field-line VTP
```

For consistency with the earlier two-script HSOS workflow, download raw
full-disk HSOS files first:

```powershell
python hsos_pipeline\download_hsos_full_disk_magnetogram.py `
  --cr 2200 `
  --out hsos_pipeline\downloads\full_disk_cr2200 `
  --kind c2
```

Download a raw full-disk CR range:

```powershell
python hsos_pipeline\download_hsos_full_disk_magnetogram.py `
  --start_cr 2200 `
  --end_cr 2230 `
  --out hsos_pipeline\downloads\full_disk_cr2200_2230 `
  --kind c2
```

Run raw full-disk composition and VTK generation:

```powershell
python hsos_pipeline\run_hsos_full_disk_pipeline.py `
  --input_dir hsos_pipeline\downloads\full_disk_cr2200 `
  --hmi hmi_pipeline\downloads\synoptic\hmi.Synoptic_Mr.2200.fits `
  --work_dir hsos_pipeline\runs\cr2200_full_disk
```

Fast smoke-test parameters:

```powershell
python hsos_pipeline\run_hsos_full_disk_pipeline.py `
  --input_dir test\hsos_full_disk `
  --hmi test\hmi\hmi.Synoptic_Mr.2200.fits `
  --work_dir hsos_pipeline\runs\cr2200_full_disk_smoke `
  --topk 2 `
  --skip_field_lines
```

Optional: download already-composed HSOS synoptic FITS by Carrington rotation:

```powershell
python hsos_pipeline\download_hsos_synoptic.py --list_available

python hsos_pipeline\download_hsos_synoptic.py `
  --cr 2144 `
  --out hsos_pipeline\downloads\synoptic
```

Use an explicit HSOS synoptic FITS:

```powershell
python hsos_pipeline\run_hsos_pipeline.py `
  --map "hsos_pipeline\downloads\synoptic\hsos_fd_CR2144.fits" `
  --work_dir hsos_pipeline\runs\test
```

Use a directory and let the script choose a file:

```powershell
python hsos_pipeline\run_hsos_pipeline.py `
  --hsos_root "path\to\hsos_downloaded_data" `
  --work_dir hsos_pipeline\runs\test
```

Fast smoke-test parameters:

```powershell
python hsos_pipeline\run_hsos_pipeline.py `
  --map "path\to\hsos_synoptic.fits" `
  --work_dir hsos_pipeline\runs\smoke `
  --nrho 6 `
  --nseeds 8 `
  --max_steps 300 `
  --seed_mode random
```

Default outputs:

```text
<work_dir>\fits\<selected_hsos_file>.fits
<work_dir>\vtk\<selected_hsos_file>_true_photosphere_br_sphere_poly.vtp
<work_dir>\vtk\<selected_hsos_file>_field_lines_only.vtp
<work_dir>\level1\CR<cr>_HSOS_level1_standardized_br.fits
<work_dir>\level1\CR<cr>_HSOS_level1_standardized_br_valid_mask.fits
<work_dir>\level1\CR<cr>_HSOS_level1_standardized_br.png
<work_dir>\level1\CR<cr>_HSOS_level1_standardized_br_qc.json
```
