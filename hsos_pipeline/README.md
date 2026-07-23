# HSOS Pipeline

This folder contains the official HSOS synoptic-map downloader and pipeline,
plus a separate raw full-disk reconstruction workflow.

The publication examples preserve their actual HSOS provenance: CR2144 uses
the official HSOS Carrington synoptic product, while CR2200 uses a synoptic map
reconstructed from 135 archived full-disk C2 magnetograms. Both routes end at
the same formal Level 1 interface:

```text
official HSOS synoptic FITS OR reconstructed full-disk synoptic FITS
  -> common-grid longitude-normalized, flux-balanced Level 1 FITS/PNG/QC
  -> formal Level 2 PFSS -> Level 3 VTP -> Level 4 diagnostics
```

The unified controller selects this route by default with
`--hsos-input synoptic`. It downloads from the official HSOS synoptic archive.
The official HSOS array is reversed along Carrington longitude after the
conservative Level 1 remap so that solar structures follow the same stored
longitude convention as the HMI and GONG Level 1 FITS. The decision was
validated independently against both references for CR2144. The Level 1 FITS
records this operation as `LONFLIP = T`; use
`--level1_no_hsos_lon_flip` only for orientation diagnostics.
Official maps such as CR2246 use `-32767` for pixels outside their supplied
latitude coverage. The HSOS Level 1 route treats that value as missing data,
records `INVAL`/`NINVAL` in the output FITS, and retains the remapped validity
mask before filling the PFSS boundary grid.
Raw full-disk composition is selected explicitly with `--hsos-input full-disk`.
For CR2200 the C2 longitudinal magnetograms are mapped and weighted directly;
the resulting unsmoothed reconstruction is the Level 1 source map. The older
two-frame AL5 difference proxy remains a legacy route and must not be described
as a calibrated magnetic-field measurement.

Official Level 1 download and run:

```powershell
python -m pfss_pipeline.cli run `
  --source hsos `
  --cr 2144 `
  --hsos-input synoptic `
  --skip-sphere `
  --skip-field-lines
```

The direct synoptic-FITS route is also available:

```text
downloaded HSOS synoptic FITS
  -> photospheric sphere VTP
  -> PFSS magnetic field-line VTP
```

Legacy reconstruction only: download raw full-disk HSOS files:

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

Download the official HSOS synoptic FITS by Carrington rotation:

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
