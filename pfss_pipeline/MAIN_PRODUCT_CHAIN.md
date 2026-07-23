# Formal publication product chain

The paper and released dataset use one canonical dependency chain:

```text
source archive
  -> source-specific ingestion / HSOS reconstruction
  -> Level 1 standardized, flux-balanced FITS
  -> Level 2 PFSS native-grid HDF5 and source-surface FITS
  -> Level 3 photosphere, source-surface, and field-line VTP
  -> Level 4 diagnostics and cross-source ODR products
```

`python -m pfss_pipeline.cli run` follows this chain by default. The historical
source scripts still contain direct PFSS/VTK exporters for reproducibility of
older runs, but those exporters are enabled only by
`--legacy-direct-products` and are not part of the paper's product lineage.

## Why the historical outputs are not interchangeable

A CR2144 audit found that the historical and formal products were generated
from different boundary grids and exporters:

| Product | Historical points / lines | Formal points / lines |
|---|---:|---:|
| HMI photosphere | 5,184,000 points | 260,281 points |
| GONG photosphere | 64,800 points | 260,281 points |
| HMI field lines | 1,106 lines | 1,121 lines |
| GONG field lines | 1,124 lines | 1,130 lines |

The historical HMI sphere retained the 3600 x 1440 source grid, the historical
GONG sphere retained the 360 x 180 source grid, and their direct field-line
exporters did not consume the formal Level 1 FITS. Numerical identity is
therefore neither observed nor expected. The formal runner resolves this by
using the same 360 x 720 Level 1 contract, PFSS settings, deterministic seed,
and VTP schema for every source.

## Standard model settings

- Common Level 1 grid: 360 latitude cells x 720 longitude cells, Carrington CEA
- PFSS radial cells: 40
- Source-surface radius: 2.5 solar radii
- Field-line seeds: 1200, balanced mode
- Random seed: 2026
- Maximum tracing steps: 6000
- Cross-source ODR: 2 x 2 Level 1 cell averages, latitude within +/-60 degrees,
  and absolute field clipped at 25 G
- Level 4 neutral-line radii: 1.0, 1.25, 1.5, 2.0, and 2.5 solar radii
- Neutral-line extraction: normalized Gaussian smoothing with sigma = 1 CEA
  cell, periodic longitude, and a minimum retained contour length of 1 degree

## Level 4 scientific interpretation and files

For each source, Level 4 contains the unsmoothed PFSS radial-field samples in
multi-extension FITS, zero-contour coordinates in CSV, a PNG quicklook, and a
JSON parameter/QC record with hashes and contour statistics. The photospheric
zero contour is called the PIL. Intermediate-height zero contours are called
height-dependent neutral lines or polarity-separation structures. Only the
source-surface zero contour may be described as a geometric proxy for the base
of the heliospheric current sheet. Since PFSS assumes `curl(B) = 0`, no
physical coronal current density or current sheet is computed.

The reproducible two-rotation benchmark is configured in
`configs/dual_rotation_publication.json` and is launched with:

```powershell
python -m pfss_pipeline.cli batch --config pfss_pipeline\configs\dual_rotation_publication.json
```

It runs rotations and sources sequentially and writes machine-readable JSON
and CSV timing reports for source ingestion, HSOS reconstruction, Level 1,
PFSS, field-line tracing, Level 4, and total wall time.
