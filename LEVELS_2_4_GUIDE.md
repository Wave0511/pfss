# PFSS Level 2-4 Publication Products

This is an independent post-Level-1 workflow. It does not modify or replace
the HMI, GONG, HSOS, or unified pipeline entry points.

## Input

Use the formal common-grid, flux-balanced Level 1 FITS products. All sources
in one command must have the same Carrington rotation and grid shape.

## Command

```powershell
python -m pfss_pipeline.products `
  --level1 runs\cr2200\outputs\hmi\level1\CR2200_HMI_level1_standardized_br.fits `
  --level1 runs\cr2200\outputs\gong\level1\CR2200_GONG_level1_standardized_br.fits `
  --level1 runs\cr2200\outputs\hsos\level1\CR2200_HSOS_level1_standardized_br.fits `
  --out publication_products\cr2200
```

The defaults match the established model parameters: `nrho=40`, `rss=2.5`,
`nseeds=1200`, balanced seed sampling, and `max_steps=6000`. Randomized seed
placement is reproducible with `--random-seed 2026`.

## Output Levels

```text
publication_products/cr2200/
  manifest_level2_4.json
  hmi/
    level2/
      CR2200_HMI_level2_pfss_native_grid.h5
      CR2200_HMI_level2_source_surface_br.fits
      CR2200_HMI_level2_qc.json
    level3/
      CR2200_HMI_level3_photosphere_br.vtp
      CR2200_HMI_level3_source_surface_br.vtp
      CR2200_HMI_level3_field_lines.vtp
      CR2200_HMI_level3_seeds.csv
      CR2200_HMI_level3_qc.json
    level4/
      CR2200_HMI_level4_radial_flux_profile.csv
      CR2200_HMI_level4_pfss_diagnostics.png
      CR2200_HMI_level4_qc.json
  gong/
  hsos/
  level4_cross_source/
```

Level 2 HDF5 stores all three components on PFSSPy's native staggered grid.
Their different dimensions are intentional and preserve the finite-volume
solution without interpolation. Coordinate arrays and component conventions
are stored with the datasets.

Level 3 stores scientifically unmodified coordinates. No display-only polar
stretch is applied. Ambiguous/incomplete traces are retained and labelled by
default; pass `--drop-ambiguous` only when a filtered visualization is needed.
The seed table records each trace point count, and QC reports any seed that did
not produce an exportable VTK polyline.

Level 4 includes boundary reproduction, signed/unsigned flux profiles,
topology counts, common-grid pairwise statistics, area-averaged ODR fits to
HMI, calibrated diagnostic FITS, and residual FITS. It never auto-flips or
rolls a formal Level 1 map.
