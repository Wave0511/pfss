from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from pfss_pipeline.level1 import (
    build_level1_product,
    canonicalize_cea_for_display,
    conservative_cea_regrid,
)


def cea_header(nlat: int, nlon: int, cdelt1: float | None = None) -> fits.Header:
    header = fits.Header()
    header["CTYPE1"] = "CRLN-CEA"
    header["CTYPE2"] = "CRLT-CEA"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "Sine Latitude"
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = (nlat + 1.0) / 2.0
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CDELT1"] = cdelt1 if cdelt1 is not None else 360.0 / nlon
    header["CDELT2"] = 2.0 / nlat
    header["BUNIT"] = "G"
    header["CAR_ROT"] = 2200
    return header


class Level1Tests(unittest.TestCase):
    def test_input_sentinel_is_excluded_before_regrid_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "hsos_fd_CR2246.fits"
            data = np.full((6, 12), 3.0, dtype=np.float64)
            data[:2] = -32767.0
            fits.PrimaryHDU(data=data).writeto(input_path)

            product = build_level1_product(
                input_fits=input_path,
                output_dir=root / "level1",
                source_name="HSOS",
                cr=2246,
                output_shape=(6, 12),
                write_png=False,
                invalid_sentinel=-32767.0,
            )

            with fits.open(product.fits_path, memmap=False) as hdul:
                output = np.asarray(hdul[0].data, dtype=np.float64).copy()
            header = fits.getheader(product.fits_path)
            qc = json.loads(product.qc_path.read_text(encoding="utf-8"))
            self.assertLess(float(np.nanmax(np.abs(output))), 1e-5)
            self.assertEqual(header["INVAL"], -32767.0)
            self.assertEqual(header["NINVAL"], 24)
            self.assertEqual(qc["input_invalid_pixel_count"], 24)
            self.assertLess(product.valid_fraction, 1.0)

    def test_display_order_follows_wrapped_negative_longitude_wcs(self):
        data = np.arange(8, dtype=np.float64).reshape(2, 4)
        header = fits.Header()
        header["CRPIX1"] = 2.5
        header["CRVAL1"] = 180.0
        header["CDELT1"] = -90.0
        header["CDELT2"] = 1.0

        displayed = canonicalize_cea_for_display(data, header)

        np.testing.assert_array_equal(displayed, data[:, ::-1])

    def test_conservative_regrid_preserves_constant_field(self):
        source = np.full((7, 11), 12.5, dtype=np.float64)
        output = conservative_cea_regrid(source, cea_header(7, 11), (13, 17))
        self.assertEqual(output.shape, (13, 17))
        np.testing.assert_allclose(output, 12.5, rtol=0.0, atol=1e-12)

    def test_negative_longitude_step_is_mapped_to_canonical_order(self):
        nlat, nlon = 4, 8
        header = cea_header(nlat, nlon, cdelt1=-45.0)
        centers = np.mod((np.arange(nlon) + 1.0 - header["CRPIX1"]) * header["CDELT1"], 360.0)
        source = np.tile(centers, (nlat, 1))
        output = conservative_cea_regrid(source, header, (nlat, nlon))
        np.testing.assert_allclose(output[0], np.arange(nlon) * 45.0, rtol=0.0, atol=1e-12)

    def test_product_is_common_grid_and_flux_balanced(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "input_cr2200.fits"
            y, x = np.mgrid[-1.0:1.0:12j, 0.0:2.0 * np.pi:24j]
            source = 5.0 + 3.0 * np.sin(x) + y
            fits.PrimaryHDU(source.astype(np.float32), header=cea_header(12, 24)).writeto(source_path)

            product = build_level1_product(
                source_path,
                root / "level1",
                "TEST",
                cr=2200,
                output_shape=(6, 12),
                write_png=False,
            )

            with fits.open(product.fits_path, memmap=False) as hdul:
                data = np.array(hdul[0].data, copy=True)
                header = hdul[0].header.copy()
            self.assertEqual(data.shape, (6, 12))
            self.assertTrue(header["FLUXBAL"])
            self.assertEqual(header["PRODLEV"], 1)
            self.assertEqual(header["CAR_ROT"], 2200)
            self.assertAlmostEqual(float(np.nanmean(data)), 0.0, places=6)
            self.assertAlmostEqual(product.net_flux_after_g_sr, 0.0, places=6)

            with open(product.qc_path, encoding="utf-8") as handle:
                qc = json.load(handle)
            self.assertEqual(qc["output_shape"], [6, 12])
            self.assertEqual(len(qc["input_sha256"]), 64)
            self.assertEqual(len(qc["output_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
