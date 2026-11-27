"""Selected-SMAT gap filling, shared l=1..3 constraints and actual VTP traces.

Inputs must be canonical CEA maps in gauss. This is a model-boundary branch,
not a replacement for independent observational products or an ODR analysis.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import csv
import gc
import json
from pathlib import Path
import time

import numpy as np
from astropy.io import fits
import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sunpy.map

from . import fieldline_numerics as num
from .products.common import software_versions, write_json

SOURCES = ('HMI', 'GONG', 'SMAT')
REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / 'pfss_pipeline/configs/shared_loworder_cr2200_cr2284.json'


def file_record(path):
    path = Path(path).resolve()
    info = path.stat()
    return dict(path=str(path), bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def read_boundary(path, cr, source):
    """Reject ambiguous geometry rather than silently flip or shift a map."""
    data, h = fits.getdata(path, header=True)
    data = np.asarray(data, dtype=float)
    if int(h.get('CAR_ROT', -1)) != cr:
        raise ValueError(f'CR mismatch: expected {cr}, got {h.get("CAR_ROT")}: {path}')
    label = str(h.get('SRCINST', h.get('SRCNAME', ''))).upper()
    if label == 'HSOS':
        label = 'SMAT'
    if label != source:
        raise ValueError(f'Source mismatch: expected {source}, got {label}: {path}')
    if h.get('BNDMODE') == 'shared-loworder':
        raise ValueError(f'Input already contains shared low-order constraints; use original source boundaries: {path}')
    if data.shape != num.SHAPE:
        raise ValueError(f'Expected canonical CEA shape {num.SHAPE}: {path}')
    if h.get('CTYPE1') != 'CRLN-CEA' or h.get('CTYPE2') != 'CRLT-CEA':
        raise ValueError(f'Expected Carrington CEA coordinates: {path}')
    if not u.Unit(h.get('BUNIT', '')).is_equivalent(u.G):
        raise ValueError(f'Expected magnetic field units: {path}')
    data = data * u.Unit(h['BUNIT']).to(u.G)
    solar_map = sunpy.map.GenericMap(data, h)
    yy, xx = np.meshgrid(np.arange(num.SHAPE[0]), np.arange(num.SHAPE[1]), indexing='ij')
    # Checking all centers prevents center/edge, longitude sign and latitude errors.
    world = solar_map.pixel_to_world(xx * u.pix, yy * u.pix)
    dl = (world.lon.deg - num.LON[None, :] + 180) % 360 - 180
    ds = np.sin(world.lat.to_value(u.rad)) - num.SINE[:, None]
    if np.max(np.abs(dl)) > 1e-6 or np.max(np.abs(ds)) > 1e-8:
        raise ValueError(f'Grid is not canonical pixel-centered CEA; standardize explicitly: {path}')
    if np.isinf(data).any() or (source != 'SMAT' and not np.isfinite(data).all()):
        raise ValueError(f'Invalid/missing values in {source}: {path}')
    if not np.isfinite(data).any():
        raise ValueError(f'No observed values: {path}')
    return data, h


def fill_smat_gaps(maps):
    """Fit positive Huber donors on the same training mask as the chosen G4."""
    observed = maps['SMAT']
    valid = np.isfinite(observed)
    result = dict(maps)
    if valid.all():
        return result, dict(missing_pixels=0, donor_coefficients={}, note='No gap filling required.')
    local = num.LON % 30
    usable = (local >= 3) & (local <= 27)
    train = (valid & (np.abs(num.LAT[:, None]) <= 45) & usable[None, :]
             & ((num.LON // 30 % 3 != 0)[None, :]))
    if np.count_nonzero(train) < 30:
        raise ValueError('Insufficient valid low-latitude training pixels for SMAT gap filling.')
    for src in ('HMI', 'GONG'):
        if np.std(maps[src][train]) < 1e-8:
            raise ValueError(f'Degenerate donor training values: {src}')
    coef = {src: num.affine(maps[src][train], observed[train]) for src in ('HMI', 'GONG')}
    donor = sum(coef[src][0] * maps[src] + coef[src][1] for src in coef) / 2
    result['SMAT'] = np.where(valid, observed, donor)
    np.testing.assert_array_equal(result['SMAT'][valid], observed[valid])
    return result, dict(missing_pixels=int((~valid).sum()), missing_fraction=float((~valid).mean()),
                        donor_coefficients={src: value.tolist() for src, value in coef.items()},
                        note='Positive-gain Huber fit, not ODR; valid pixels unchanged before balance.')


def constrain(maps, mode='shared-loworder'):
    if mode not in ('shared-loworder', 'independent'):
        raise ValueError(f'Unknown boundary mode: {mode}')
    balanced = {src: a - a.mean() for src, a in maps.items()}
    if not all(np.isfinite(a).all() for a in balanced.values()):
        raise ValueError('All boundary values must be finite before the harmonic projection.')
    basis, labels = num.low_basis()
    gram = basis.T @ basis
    coeff = {src: np.linalg.solve(gram, basis.T @ a.ravel()) for src, a in balanced.items()}
    common = (coeff['HMI'] + coeff['GONG']) / 2
    output = balanced if mode == 'independent' else {
        src: a + (basis @ (common - coeff[src])).reshape(num.SHAPE) for src, a in balanced.items()}
    output = {src: a - a.mean() for src, a in output.items()}
    after = {src: np.linalg.solve(gram, basis.T @ a.ravel()) for src, a in output.items()}
    remainder_error = {src: float(np.max(np.abs(
        (output[src] - balanced[src]).ravel() - basis @ (after[src] - coeff[src])))) for src in SOURCES}
    if max(remainder_error.values()) > 1e-8:
        raise RuntimeError('Non-low-order structure changed unexpectedly.')
    if mode == 'shared-loworder' and max(np.max(np.abs(c - common)) for c in after.values()) > 1e-8:
        raise RuntimeError('Common low-order coefficient validation failed.')
    return output, dict(mode=mode, harmonic_labels=labels, coefficients_before={s: c.tolist() for s,c in coeff.items()},
                        coefficients_after={s: c.tolist() for s,c in after.items()}, common_coefficients=common.tolist(),
                        orthogonal_remainder_max_error_g=remainder_error,
                        balance_offsets_g={s: float(a.mean()) for s,a in maps.items()})


def model_header(header, source, cr, mode):
    h = fits.Header(dict(num.pfsspy.utils.carr_cea_wcs_header(
        header['DATE-OBS'], (num.SHAPE[1], num.SHAPE[0]), map_center_longitude=180 * u.deg)))
    for key in ('HGLN_OBS', 'HGLT_OBS', 'DSUN_OBS', 'RSUN_REF'):
        if key in header:
            h[key] = header[key]
    h['CAR_ROT'], h['SRCINST'], h['BUNIT'] = cr, source, 'G'
    h['FLUXBAL'], h['PHYSVAL'] = True, False
    h['BNDMODE'], h['NRHO'], h['RSS_RSUN'] = mode, num.NRHO, num.RSS
    h['CONTENT'] = 'Processed PFSS model boundary; not an independent observation'
    h.add_history('No added Gaussian smoothing. See boundary_processing.json for missing-data and harmonic constraints.')
    return h


def annotate(mesh, cr, source, mode):
    mesh.field_data['carrington_rotation'] = np.array([cr])
    mesh.field_data['source'] = np.array([source])
    mesh.field_data['boundary_mode'] = np.array([mode])
    mesh.field_data['coordinate_frame'] = np.array(['Carrington Cartesian; z=north, x=lon0, y=lon90'])
    mesh.field_data['coordinate_units'] = np.array(['R_sun'])


def run_case(dest, boundary, header, cr, source, mode, render=True):
    start = time.perf_counter()
    output = num.stable_pfss(sunpy.map.GenericMap(boundary, header), num.NRHO, num.RSS)
    qc = num.solve_qc(output, boundary)
    qc['solve_seconds'] = time.perf_counter() - start
    print(f'[SOLVED] CR{cr} {source}: {qc["solve_seconds"]:.1f}s', flush=True)
    ss = np.asarray(output.source_surface_br.data)
    sh = header.copy()
    sh['R_RSUN'] = num.RSS
    sh['RSUN_REF'] = 695700000 * num.RSS
    fits.PrimaryHDU(ss, sh).writeto(dest / 'source_surface_br.fits', checksum=True)
    started = time.perf_counter()
    poly, rows, tolerance = num.trace(output)
    qc['trace_seconds'] = time.perf_counter() - started
    annotate(poly, cr, source, mode)
    poly.field_data['class_meaning'] = np.array(['+1 outward-open; -1 inward-open; 0 closed; 2 uncertain'])
    poly.set_active_scalars('line_class', preference='cell')
    poly.save(dest / 'field_lines.vtp', binary=True)
    reliable = np.asarray(poly.cell_data['line_class']) != 2
    display = poly.extract_cells(reliable).extract_surface()
    display.save(dest / 'field_lines_display.vtp', binary=True)
    low = reliable & (np.abs(poly.cell_data['latitude_deg']) <= 45)
    poly.extract_cells(low).extract_surface().save(dest / 'field_lines_seedlat45.vtp', binary=True)
    with (dest / 'seeds_and_lines.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sphere = num.surface(boundary)
    annotate(sphere, cr, source, mode)
    sphere.set_active_scalars('B_r_G', preference='cell')
    sphere.save(dest / 'photosphere_br.vtp', binary=True)
    if render:
        num.render(poly, sphere, dest / 'field_lines.png')
    qc.update(cr=cr, source=source, boundary_mode=mode, seeds=len(rows), exported=poly.n_cells,
              open_positive=sum(r['line_class'] == 1 for r in rows),
              open_negative=sum(r['line_class'] == -1 for r in rows),
              closed=sum(r['line_class'] == 0 for r in rows), uncertain=sum(r['line_class'] == 2 for r in rows),
              adaptive_retries=sum(r['adaptive_retry'] for r in rows),
              retry_budget_exceeded=sum(r['retry_budget_exceeded'] for r in rows),
              endpoint_tolerance_rsun=tolerance, total_seconds=time.perf_counter() - start,
              note='Full VTP retains uncertain traces; display VTP excludes them. No stretching or manual extension.')
    write_json(dest / 'qc.json', qc)
    print(f'[VTP] CR{cr} {source}: {poly.n_cells} lines, {qc["uncertain"]} uncertain', flush=True)
    del output, poly, sphere, display
    gc.collect()
    return qc


def assemble(root, rotations, mode):
    fig, axes = plt.subplots(len(rotations), 3, figsize=(12, 4.25 * len(rotations)), squeeze=False)
    for idx, (cr, src) in enumerate((cr, src) for cr in rotations for src in SOURCES):
        ax = axes.flat[idx]
        image = plt.imread(root / f'CR{cr}' / src / 'field_lines.png')
        if np.std(image[:, :, :3]) < .03:
            raise RuntimeError(f'Blank rendering: CR{cr} {src}')
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(f'({chr(97 + idx)}) CR{cr} {src}', fontsize=15, labelpad=7)
    title = 'C: shared low-order field (l = 1-3)' if mode == 'shared-loworder' else 'Independent low-order fields (SMAT gaps filled)'
    fig.suptitle(title, fontsize=15, y=.99)
    fig.subplots_adjust(left=.025, right=.975, bottom=.045, top=.95, wspace=.055, hspace=.14)
    fig.savefig(root / 'field_lines_comparison.png', dpi=180)
    fig.savefig(root / 'field_lines_comparison.pdf', dpi=180)
    plt.close(fig)


def run(config_path, out=None, mode='shared-loworder', prepare_only=False, render=True):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    rotations = config['rotations']
    crs = [int(item['cr']) for item in rotations]
    if not crs or len(set(crs)) != len(crs):
        raise ValueError('Expected nonempty, distinct CR entries.')
    if mode not in ('shared-loworder', 'independent'):
        raise ValueError(f'Unknown mode: {mode}')
    root = Path(out).resolve() if out else REPO / 'runs' / ('fieldlines_' + mode + '_' + time.strftime('%Y%m%d_%H%M%S'))
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing results: {root}. Choose a new --out.')
    # Validate every CR/source before creating output or starting any solve.
    batches, inputs = [], []
    for item in rotations:
        cr = int(item['cr'])
        maps, headers = {}, {}
        for src in SOURCES:
            path = (config_path.parent / item['sources'][src]).resolve()
            maps[src], headers[src] = read_boundary(path, cr, src)
            inputs.append(dict(cr=cr, source=src, **file_record(path)))
        expected_candidate = item.get('smat_candidate')
        if expected_candidate and headers['SMAT'].get('CANDIDAT') != expected_candidate:
            raise ValueError(f'Frozen SMAT candidate mismatch for CR{cr}; check config and input snapshot.')
        batches.append((cr, maps, headers))
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='preparing', mode=mode, config=config, inputs=inputs,
                    versions=software_versions(), settings=dict(shape=num.SHAPE, nrho=num.NRHO, rss=num.RSS,
                    nseeds=num.NSEEDS, seed_radius=num.SEED_RADIUS, step=num.STEP, max_steps=num.MAX_STEPS,
                    retry_atol=1e-6, retry_rtol=1e-6, retry_max_evaluations=6000, retry_seconds=10),
                    scientific_note='Shared low-order agreement is imposed, not independent validation. SMAT input is a previously selected candidate; no raw-disk reconstruction or re-selection here.')
    write_json(root / 'manifest.json', manifest)
    cases = []
    for cr, maps, headers in batches:
        filled, gap_qc = fill_smat_gaps(maps)
        constrained, harmonic_qc = constrain(filled, mode)
        write_json(root / f'CR{cr}' / 'boundary_processing.json', dict(gap_filling=gap_qc, harmonics=harmonic_qc))
        for src in SOURCES:
            dest = root / f'CR{cr}' / src
            dest.mkdir(parents=True)
            h = model_header(headers['HMI'], src, cr, mode)
            fits.PrimaryHDU(maps[src], headers[src]).writeto(dest / 'input_boundary.fits', checksum=True)
            fits.PrimaryHDU(constrained[src], h).writeto(dest / 'model_boundary.fits', checksum=True)
            cases.append((dest, constrained[src], h, cr, src))
    manifest['status'] = 'boundaries_prepared' if prepare_only else 'running'
    write_json(root / 'manifest.json', manifest)
    if not prepare_only:
        manifest['cases'] = [run_case(*case, mode=mode, render=render) for case in cases]
        if render:
            assemble(root, crs, mode)
        manifest['status'] = 'complete'
        write_json(root / 'manifest.json', manifest)
    print(f'[OUTPUT] {root}', flush=True)
    return root


def add_arguments(parser):
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='CR/source FITS manifest. Paths resolve relative to this JSON.')
    parser.add_argument('--out', help='Fresh output directory; existing nonempty directories are never overwritten.')
    parser.add_argument('--mode', choices=('shared-loworder', 'independent'), default='shared-loworder')
    parser.add_argument('--prepare-only', action='store_true', help='Validate and write boundaries without PFSS/tracing.')
    parser.add_argument('--no-render', action='store_true', help='Write actual VTP data without PNG/PDF rendering.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    run(args.config, args.out, args.mode, args.prepare_only, not args.no_render)


if __name__ == '__main__':
    main()
