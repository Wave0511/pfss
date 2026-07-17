# HMI Pipeline

This folder contains the HMI `hmi.synoptic_mr_polfil_720s` download/reference
scripts and the formal HMI PFSS/VTK pipeline.

Copied files:

```text
download_hmi_jsoc_original.py
  Original JSOC/Fido HMI synoptic download example copied from D:\pfss.

download_hmi_synoptic.py
  Download HMI synoptic FITS files by Carrington rotation.

run_hmi_pipeline.py
  Run HMI hmi.synoptic_mr_polfil_720s FITS -> Level 1 FITS/PNG/QC + magnetogram PNG + sphere VTK + PFSS field-line VTK.

pfss_hmi_vtk_original.py
  Original HMI PFSS-to-VTK script copied from D:\pfss, kept as reference.
```

Formal data source:

```text
JSOC/Fido series: hmi.synoptic_mr_polfil_720s
```

Use an already available HMI polfil FITS:

```powershell
python hmi_pipeline\run_hmi_pipeline.py `
  --map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits `
  --work_dir hmi_pipeline\runs\cr2200
```

Find a local polfil FITS by Carrington rotation:

```powershell
python hmi_pipeline\run_hmi_pipeline.py `
  --cr 2200 `
  --hmi_root hmi_pipeline\downloads\synoptic `
  --work_dir hmi_pipeline\runs\cr2200
```

Download with JSOC/Fido, then run:

```powershell
python hmi_pipeline\run_hmi_pipeline.py `
  --cr 2200 `
  --download `
  --email you@example.com `
  --work_dir hmi_pipeline\runs\cr2200
```

Fast smoke-test example:

```powershell
python hmi_pipeline\run_hmi_pipeline.py `
  --map hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits `
  --work_dir hmi_pipeline\runs\cr2200_smoke `
  --nrho 6 `
  --nseeds 8 `
  --max_steps 300 `
  --seed_mode random
```

The HMI polfil map is high resolution. By default, the pipeline keeps the
original map for the photospheric sphere VTK and writes a 360 x 720 downsampled
copy for PFSS field-line tracing. Use `--no_pfss_downsample` only when you
intentionally want full-resolution PFSS.

Standard run output includes:

```text
fits/
  copied HMI polfil FITS
  optional downsampled PFSS input FITS
figures/
  hmi_synoptic_map.png
vtk/
  photospheric sphere VTP
  PFSS field-line VTP
qc/
  hmi_qc.json
level1/
  CR<cr>_HMI_level1_standardized_br.fits
  CR<cr>_HMI_level1_standardized_br_valid_mask.fits
  CR<cr>_HMI_level1_standardized_br.png
  CR<cr>_HMI_level1_standardized_br_qc.json
```

The 2D magnetogram figure uses a symmetric Br color scale of +/-25 G by
default. Use `--magnetogram_vabs`, `--figure_dpi`, `--no_gap_fill`, or
`--skip_figures` to adjust this plotting step.

Optional direct static-URL download for `hmi.Synoptic_Mr` testing:

```powershell
python hmi_pipeline\download_hmi_synoptic.py `
  --cr 2200 `
  --out hmi_pipeline\downloads\synoptic
```

Download a CR range:

```powershell
python hmi_pipeline\download_hmi_synoptic.py `
  --start_cr 2200 `
  --end_cr 2230 `
  --out hmi_pipeline\downloads\synoptic
```

Explicit JSOC/Fido `hmi.synoptic_mr_polfil_720s` download:

```powershell
python hmi_pipeline\download_hmi_synoptic.py `
  --cr 2200 `
  --method fido `
  --email you@example.com `
  --out hmi_pipeline\downloads\synoptic
```

You can also set `JSOC_EMAIL` instead of passing `--email` for Fido mode.
