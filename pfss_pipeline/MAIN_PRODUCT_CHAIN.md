# Formal publication product chain

The selected shared-low-order field-line workflow is a separately labelled
model experiment: `python run_fieldlines.py`. It does not overwrite this
independent product chain or claim that old Level 4 diagnostics belong to
its new boundary. See [FIELDLINE_WORKFLOW.md](../FIELDLINE_WORKFLOW.md).

The independent workflow uses one canonical dependency chain:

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
- Cross-source ODR: non-overlapping block averages reduced to a 180 x 360 block
  grid, at least 75% pairwise common support per block, block centres within
  +/-60 degrees latitude, no field-strength cut, equal implicit weights, and no
  correlation-selected flip or longitude roll. On the 360 x 720 Level 1 grid
  that is a 2 x 2 block; on a 1440 x 3600 comparison grid the same block grid
  is 8 x 10. HMI is always the dependent variable.
- Level 4 neutral-line radii: 1.0, 1.25, 1.5, 2.0, and 2.5 solar radii
- Neutral-line extraction: normalized Gaussian smoothing with sigma = 1 CEA
  cell, periodic longitude, and a minimum retained contour length of 1 degree

## Where the published cross-source statistics come from

The paper's full-resolution pairwise statistics and its ODR tables were produced
on the 1440 x 3600 WCS-coregistered, commonly smoothed comparison grid
(5,184,000 pixels for a complete pair; 56,160 ODR blocks within +/-60 degrees).
That audit branch is not part of this repository. The nearest in-repo analyses
are different measurements and do not reproduce those numbers:

| Analysis | Grid | Smoothing |
|---|---|---|
| Paper Tables 5-6 (external audit branch) | 1440 x 3600 | shared Gaussian, sigma = 3 comparison pixels |
| `pfss_pipeline/publication_figures.py` | 360 x 720 Level 1 | none |
| `pfss_pipeline/products/level4.py` | 360 x 720 Level 1 (259,200 cells) | none |

The first two rows share the same 180 x 360 ODR block grid, so their slopes are
broadly comparable. Their correlation coefficients and RMSD values are not,
because the comparison-grid smoothing changes both. `products/level4.py` reports
pairwise metrics only and fits no regression. Quote repository numbers and paper
numbers separately, and say which grid each belongs to.

## Level 4 scientific interpretation and files

For each source, Level 4 contains the unsmoothed PFSS radial-field samples in
multi-extension FITS, zero-contour coordinates in CSV, a PNG quicklook, and a
JSON parameter/QC record with hashes and contour statistics. The photospheric
zero contour is called the PIL. Intermediate-height zero contours are called
height-dependent neutral lines or polarity-separation structures. Only the
source-surface zero contour may be described as a geometric proxy for the base
of the heliospheric current sheet. Since PFSS assumes `curl(B) = 0`, no
physical coronal current density or current sheet is computed.

The current CR2200/CR2284 input-path template is
`configs/cr2200_cr2284.json`. Replace its example paths with the selected
observations and launch it with:

```powershell
python -m pfss_pipeline.cli batch --config pfss_pipeline\configs\cr2200_cr2284.json
```

The older `configs/dual_rotation_publication.json` preserves the historical
CR2144/CR2200 benchmark and its local archive paths.

The batch runner processes rotations and sources sequentially and writes machine-readable JSON
and CSV timing reports for source ingestion, HSOS reconstruction, Level 1,
PFSS, field-line tracing, Level 4, and total wall time.
