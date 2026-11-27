from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
import astropy.units as u

from pfss_pipeline import constrained_fieldlines as flow
from pfss_pipeline import fieldline_numerics as num


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        shape = (24, 48)
        lon = (np.arange(shape[1]) + .5) * 360 / shape[1]
        sine = -1 + (np.arange(shape[0]) + .5) * 2 / shape[0]
        self.patches = patch.multiple(num, SHAPE=shape, LON=lon, SINE=sine, LAT=np.degrees(np.arcsin(sine)))
        self.patches.start()
        self.addCleanup(self.patches.stop)
        rng = np.random.default_rng(2026)
        self.maps = {s: rng.normal(size=shape) for s in flow.SOURCES}

    def test_shared_coefficients_preserve_orthogonal_remainder(self):
        output, qc = flow.constrain(self.maps)
        for src in flow.SOURCES:
            np.testing.assert_allclose(qc['coefficients_after'][src], qc['common_coefficients'], atol=1e-10)
            self.assertLess(qc['orthogonal_remainder_max_error_g'][src], 1e-10)
            self.assertAlmostEqual(float(output[src].mean()), 0, places=12)
        self.assertFalse(np.array_equal(output['HMI'], self.maps['HMI']))

    def test_independent_is_balance_only(self):
        output, _ = flow.constrain(self.maps, 'independent')
        for src, a in self.maps.items():
            np.testing.assert_allclose(output[src], a - a.mean(), atol=1e-14)

    def test_gap_fill_preserves_original_valid_pixels(self):
        original = self.maps['SMAT'].copy()
        original[:2] = np.nan
        self.maps['SMAT'] = original
        valid = np.isfinite(original)
        output, qc = flow.fill_smat_gaps(self.maps)
        self.assertTrue(np.isfinite(output['SMAT']).all())
        np.testing.assert_array_equal(output['SMAT'][valid], original[valid])
        self.assertEqual(qc['missing_pixels'], 96)
        self.assertTrue(all(v[0] > 0 for v in qc['donor_coefficients'].values()))

    def test_no_gaps_no_donor_fit(self):
        output, qc = flow.fill_smat_gaps(self.maps)
        np.testing.assert_array_equal(output['SMAT'], self.maps['SMAT'])
        self.assertEqual(qc['donor_coefficients'], {})

    def test_grid_cr_source_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'input.fits'
            header = fits.Header(dict(num.pfsspy.utils.carr_cea_wcs_header(
                '2024-05-20', (48, 24), map_center_longitude=180 * u.deg)))
            header['CAR_ROT'], header['SRCINST'], header['BUNIT'] = 2284, 'HMI', 'G'
            fits.PrimaryHDU(self.maps['HMI'], header).writeto(path)
            actual, _ = flow.read_boundary(path, 2284, 'HMI')
            np.testing.assert_array_equal(actual, self.maps['HMI'])
            with self.assertRaisesRegex(ValueError, 'CR mismatch'):
                flow.read_boundary(path, 2200, 'HMI')
            with self.assertRaisesRegex(ValueError, 'Source mismatch'):
                flow.read_boundary(path, 2284, 'GONG')
            header['CRVAL1'] += .25
            fits.PrimaryHDU(self.maps['HMI'], header).writeto(path, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'not canonical'):
                flow.read_boundary(path, 2284, 'HMI')

    def test_source_alias_hsos_is_smat(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'input.fits'
            header = fits.Header(dict(num.pfsspy.utils.carr_cea_wcs_header(
                '2024-05-20', (48, 24), map_center_longitude=180 * u.deg)))
            header['CAR_ROT'], header['SRCNAME'], header['BUNIT'] = 2284, 'HSOS', 'G'
            fits.PrimaryHDU(self.maps['SMAT'], header).writeto(path)
            actual, _ = flow.read_boundary(path, 2284, 'SMAT')
            np.testing.assert_array_equal(actual, self.maps['SMAT'])

    def test_stable_solver_restores_kernel_and_returns_finite_field(self):
        import importlib
        import sunpy.map
        module = importlib.import_module('pfsspy.pfss')
        original = module._compute_r_term
        header = num.pfsspy.utils.carr_cea_wcs_header('2024-05-20', (48, 24), map_center_longitude=180 * u.deg)
        boundary = 5 * np.broadcast_to(num.SINE[:, None], num.SHAPE)
        output = num.stable_pfss(sunpy.map.GenericMap(boundary, header), 8, 2.5)
        self.assertIs(module._compute_r_term, original)
        self.assertTrue(np.isfinite(output.source_surface_br.data).all())
        with patch.object(num.pfsspy, 'pfss', side_effect=RuntimeError('synthetic failure')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                num.stable_pfss(sunpy.map.GenericMap(boundary, header), 8, 2.5)
        self.assertIs(module._compute_r_term, original)

    def test_cli_default_is_selected_route(self):
        from pfss_pipeline.cli import build_parser
        args = build_parser().parse_args(['fieldlines'])
        self.assertEqual(args.mode, 'shared-loworder')
        self.assertFalse(args.prepare_only)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / 'config.json'
            config.write_text('{"rotations": [{"cr": 2200}]}', encoding='utf-8')
            with self.assertRaisesRegex(FileExistsError, 'Refusing to overwrite'):
                flow.run(config, root)

    def test_seed_coordinates_are_fixed(self):
        class Output:
            coordinate_frame = 'heliographic_carrington'
        a, lon, lat = num.seeds(Output())
        b, lon2, lat2 = num.seeds(Output())
        self.assertEqual(len(a), 1200)
        np.testing.assert_array_equal(lon, lon2)
        np.testing.assert_array_equal(lat, lat2)
        np.testing.assert_allclose(a.radius.to_value(u.R_sun), 1.001)
        self.assertLess(np.max(np.abs(lat)), 85)


if __name__ == '__main__':
    unittest.main()
