"""Compare integrated G4 products with the frozen reference, without hashing."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pyvista as pv
from astropy.io import fits
from .products.common import write_json


def verify(root, reference, boundaries_only=False):
    results = []
    for cr in (2200, 2284):
        processing = json.loads((root / f'CR{cr}' / 'boundary_processing.json').read_text())
        old_processing = json.loads((reference / 'parameters.json').read_text())['rotations'][str(cr)]
        for src, coef in processing['gap_filling']['donor_coefficients'].items():
            np.testing.assert_allclose(coef, old_processing['donor_coefficients'][src], atol=1e-10, rtol=1e-10)
        for src in ('HMI', 'GONG', 'SMAT'):
            new = root / f'CR{cr}' / src
            old = reference / 'results/G4_common_loworder' / f'CR{cr}' / src
            a, h = fits.getdata(new / 'model_boundary.fits', header=True)
            b = fits.getdata(old / 'boundary.fits')
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-12)
            assert h['CAR_ROT'] == cr and h['SRCINST'] == src
            row = dict(cr=cr, source=src, boundary_max_error_g=float(np.max(np.abs(a-b))))
            if not boundaries_only:
                ss = fits.getdata(new / 'source_surface_br.fits')
                old_ss = fits.getdata(old / 'source_surface_br.fits')
                np.testing.assert_allclose(ss, old_ss, atol=1e-9, rtol=1e-10)
                poly = pv.read(new / 'field_lines.vtp')
                display = pv.read(new / 'field_lines_display.vtp')
                old_poly = pv.read(old / 'field_lines.vtp')
                classes = np.asarray(poly.cell_data['line_class'])
                assert poly.n_cells == 1200 and np.isfinite(poly.points).all()
                assert display.n_cells == np.count_nonzero(classes != 2)
                assert np.all(display.cell_data['line_class'] != 2)
                radius = np.linalg.norm(poly.points, axis=1)
                assert radius.min() >= 1 - 1e-5 and radius.max() <= 2.5 + 1e-5
                np.testing.assert_array_equal(poly.cell_data['seed_id'], np.arange(1200))
                sphere = pv.read(new / 'photosphere_br.vtp')
                np.testing.assert_allclose(sphere.cell_data['B_r_G'], a.ravel(), atol=1e-10)
                with (new / 'seeds_and_lines.csv').open(encoding='utf-8-sig', newline='') as f:
                    seeds = list(csv.DictReader(f))
                with (old / 'seeds_and_lines.csv').open(encoding='utf-8-sig', newline='') as f:
                    old_seeds = list(csv.DictReader(f))
                assert len(seeds) == len(old_seeds) == 1200
                max_seed_distance = 0.0
                for index, (seed, old_seed) in enumerate(zip(seeds, old_seeds)):
                    for key in ('longitude_deg', 'latitude_deg', 'radius_rsun'):
                        assert float(seed[key]) == float(old_seed[key])
                    lon = np.deg2rad(float(seed['longitude_deg']))
                    lat = np.deg2rad(float(seed['latitude_deg']))
                    point = float(seed['radius_rsun']) * np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
                    distance = float(np.min(np.linalg.norm(poly.get_cell(index).points-point, axis=1)))
                    max_seed_distance = max(max_seed_distance, distance)
                assert max_seed_distance < 1e-10
                agreement = float(np.mean(classes == old_poly.cell_data['line_class']))
                assert agreement >= .99, (cr, src, agreement)
                row.update(source_surface_max_error_g=float(np.max(np.abs(ss-old_ss))),
                           seeds=poly.n_cells, display_lines=display.n_cells, uncertain=int((classes==2).sum()),
                           old_new_class_agreement=agreement,
                           max_seed_to_curve_distance_rsun=max_seed_distance,
                           points=poly.n_points, old_points=old_poly.n_points)
                # Wall-clock bounded adaptive retries may differ on a loaded machine.
                if poly.n_points == old_poly.n_points and np.array_equal(poly.lines, old_poly.lines):
                    row['max_geometry_difference_rsun'] = float(np.max(np.abs(poly.points-old_poly.points)))
            results.append(row)
    report = dict(passed=True, boundaries_only=boundaries_only, reference=str(reference), cases=results,
                  scope=('All six boundary arrays and donor coefficients.' if boundaries_only else
                         'All six boundary/source-surface arrays, VTP finite/radius/class/count checks and exact seed coordinates, including seed-to-curve distance. Not a full convergence study.'))
    write_json(root / 'integration_verification.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--boundaries-only', action='store_true')
    args = parser.parse_args()
    verify(args.out, args.reference, args.boundaries_only)


if __name__ == '__main__':
    main()
