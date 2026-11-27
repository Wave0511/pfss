"""One-time import of the selected G4 inputs; never copies old result VTPs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from astropy.io import fits

from .constrained_fieldlines import REPO, read_boundary, file_record
from .products.common import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=REPO / 'runs/fieldline_inputs')
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'Input snapshot already exists: {args.out}')
    audit = json.loads((args.experiment / 'parameters.json').read_text(encoding='utf-8'))
    staged = []
    for cr in (2200, 2284):
        info = audit['rotations'][str(cr)]
        folder = args.experiment / 'inputs' / f'CR{cr}'
        name = info['candidate']['candidate']
        family, recipe = name.split('__', 1)
        observed_path = folder / 'selected/SMAT_observed.fits'
        observed = fits.getdata(observed_path)
        with np.load(folder / family / 'observed_maps.npz') as candidates:
            np.testing.assert_allclose(observed, candidates[recipe], rtol=0, atol=0, equal_nan=True)
        for source in ('HMI', 'GONG'):
            read_boundary(folder / f'{source}.fits', cr, source)
        h = fits.getheader(folder / 'HMI.fits')
        if 'HISTORY' in h:
            del h['HISTORY']
        h['CAR_ROT'], h['SRCINST'], h['BUNIT'] = cr, 'SMAT', 'G'
        h['CONTENT'] = 'Selected SMAT observed map with missing pixels; not flux balanced'
        h['FLUXBAL'] = False
        h['CANDIDAT'] = name
        h.add_history('Canonical grid/date assigned from same-CR HMI reference; original selected SMAT array verified against archived candidate NPZ.')
        staged.append((cr, folder, observed, h, info))
    for cr, folder, observed, h, info in staged:
        dest = args.out / f'CR{cr}'
        dest.mkdir(parents=True)
        for source in ('HMI', 'GONG'):
            shutil.copy2(folder / f'{source}.fits', dest / f'{source}.fits')
        fits.PrimaryHDU(observed, h).writeto(dest / 'SMAT_observed.fits', checksum=True)
        shutil.copy2(folder / 'selected/candidate_ranking.csv', dest / 'candidate_ranking.csv')
        write_json(dest / 'selection_provenance.json', dict(
            rotation=cr, selection=info, original_selected_file=file_record(folder / 'selected/SMAT_observed.fits'),
            scope='Frozen candidate and original missing mask, not a raw daily SMAT observation download.'))
    write_json(args.out / 'import.json', dict(experiment=str(args.experiment.resolve()), rotations=[2200, 2284],
               files=[file_record(p) for p in sorted(args.out.rglob('*.fits'))]))
    print(args.out.resolve())


if __name__ == '__main__':
    main()
