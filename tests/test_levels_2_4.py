from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv
from astropy.io import fits

from pfss_pipeline.products.level3 import cea_cell_surface
from pfss_pipeline.products.level4 import pair_metrics
from pfss_pipeline.products.neutral_lines import extract_zero_contours, smooth_for_contours
from pfss_pipeline.products.runner import ProductRunConfig, run_publication_products


def write_synthetic_level1(path: Path, source: str = "HMI", cr: int = 2200,
                           shape: tuple[int, int] = (18, 36)) -> None:
    nlat, nlon = shape
    sin_latitude = -1.0 + 2.0 * ((np.arange(nlat) + 0.5) / nlat)
    longitude = 2.0 * np.pi * np.arange(nlon) / nlon
    data = 5.0 * sin_latitude[:, None] + 2.0 * np.sqrt(1.0 - sin_latitude[:, None] ** 2) * np.cos(longitude)
    data -= np.mean(data)
    header = fits.Header()
    header["CONTENT"] = "Synthetic Level 1 test map"
    header["PRODLEV"] = 1
    header["SRCNAME"] = source
    header["CAR_ROT"] = cr
    header["BUNIT"] = "G"
    header["FLUXBAL"] = True
    header["CTYPE1"] = "CRLN-CEA"
    header["CTYPE2"] = "CRLT-CEA"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = (nlat + 1.0) / 2.0
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CDELT1"] = 360.0 / nlon
    header["CDELT2"] = 360.0 / (np.pi * nlat)
    header["PV2_1"] = 1.0
    header["DATE-OBS"] = "2018-02-09T22:46:24"
    fits.PrimaryHDU(data=data.astype(np.float32), header=header).writeto(path, checksum=True)
    mask_path = path.with_name(f"{path.stem}_valid_mask.fits")
    fits.PrimaryHDU(data=np.ones(shape, dtype=np.uint8), header=header).writeto(mask_path, checksum=True)


class ProductTests(unittest.TestCase):
    def test_pair_metrics_identity(self):
        values = np.arange(24, dtype=np.float64).reshape(4, 6)
        result = pair_metrics(values, values)
        self.assertAlmostEqual(result["pearson_r"], 1.0)
        self.assertAlmostEqual(result["rmse_g"], 0.0)

    def test_cea_surface_uses_one_cell_per_map_value(self):
        values = np.arange(32, dtype=np.float32).reshape(4, 8)
        surface = cea_cell_surface(values, 1.0, "HMI", 2200, "photosphere")
        self.assertEqual(surface.n_cells, values.size)
        np.testing.assert_array_equal(surface.cell_data["B_r_G"], values.ravel())
        radius = np.linalg.norm(surface.points, axis=1)
        np.testing.assert_allclose(radius, 1.0, atol=1e-6)

    def test_neutral_line_extraction_is_periodic_and_finite(self):
        nlat, nlon = 24, 48
        longitude = (np.arange(nlon) + 0.5) * 360.0 / nlon
        latitude = np.linspace(-1.0, 1.0, nlat)[:, None]
        values = latitude + 0.2 * np.cos(np.deg2rad(longitude))[None, :]
        smoothed = smooth_for_contours(values, np.ones(values.shape, dtype=bool), sigma_cells=1.0)
        contours = extract_zero_contours(smoothed, 1.0, minimum_points=4, minimum_length_deg=1.0)
        self.assertGreater(len(contours), 0)
        self.assertTrue(all(np.all(np.isfinite(item["latitude_deg"])) for item in contours))
        self.assertTrue(all(item["length_deg"] > 0.0 for item in contours))

    def test_small_end_to_end_publication_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            level1 = root / "CR2200_HMI_level1_standardized_br.fits"
            write_synthetic_level1(level1)
            output = root / "products"
            manifest = run_publication_products(
                [level1],
                ProductRunConfig(
                    output_dir=output,
                    nrho=4,
                    rss=2.5,
                    nseeds=24,
                    seed_mode="grid",
                    max_steps=1000,
                    cross_source=False,
                ),
            )
            self.assertTrue(manifest.is_file())
            level2 = output / "hmi" / "level2" / "CR2200_HMI_level2_pfss_native_grid.h5"
            with h5py.File(level2, "r") as handle:
                self.assertEqual(handle["field_face_centered/br_g"].shape, (5, 18, 36))
                self.assertEqual(handle["field_face_centered/btheta_g"].shape, (4, 19, 36))
                self.assertEqual(handle["field_face_centered/bphi_g"].shape, (4, 18, 37))
            field_lines_path = output / "hmi" / "level3" / "CR2200_HMI_level3_field_lines.vtp"
            field_lines = pv.read(field_lines_path)
            self.assertGreater(field_lines.n_cells, 0)
            self.assertIn("line_class", field_lines.cell_data)
            self.assertIn("length_rsun", field_lines.cell_data)
            self.assertIn("seed_id", field_lines.cell_data)
            self.assertTrue((output / "hmi" / "level4" / "CR2200_HMI_level4_qc.json").is_file())
            self.assertTrue(
                (output / "hmi" / "level4" / "CR2200_HMI_level4_neutral_line_fields.fits").is_file()
            )
            self.assertTrue(
                (output / "hmi" / "level4" / "CR2200_HMI_level4_neutral_line_coordinates.csv").is_file()
            )
            self.assertTrue(
                (output / "hmi" / "level4" / "CR2200_HMI_level4_neutral_lines.png").is_file()
            )
            self.assertTrue(
                (output / "hmi" / "level4" / "CR2200_HMI_level4_neutral_lines_qc.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
