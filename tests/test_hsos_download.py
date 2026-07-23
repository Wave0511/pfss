import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hsos_pipeline.download_hsos_full_disk_magnetogram import filter_fits_links
from hsos_pipeline.download_hsos_synoptic import download_crs
from hsos_pipeline.run_hsos_full_disk_pipeline import extract_al5_magnetogram


def test_filter_al5_selects_only_old_full_disk_magnetograms():
    links = [
        "Fm20131121_013212P00AL5.fit",
        "Fm20131121_013212P00C2.fits",
        "Fm20131121_013212P00C3.fits.gz",
        "preview.jpg",
    ]

    assert filter_fits_links(links, "al5") == ["Fm20131121_013212P00AL5.fit"]


def test_extract_al5_magnetogram_uses_stokes_difference():
    frame0 = np.full((4, 5), 14, dtype=np.int32)
    frame1 = np.full((4, 5), 10, dtype=np.int32)

    continuum, magnetogram = extract_al5_magnetogram(np.stack([frame0, frame1]))

    np.testing.assert_allclose(continuum, 12.0)
    np.testing.assert_allclose(magnetogram, 2.0)


class OfficialSynopticDownloadTests(unittest.TestCase):
    def test_existing_official_file_skips_remote_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "hsos_fd_CR2144.fits"
            expected.touch()
            args = SimpleNamespace(
                cr=[2144],
                start_cr=None,
                end_cr=None,
                out=tmp,
                base_url="http://sun.bao.ac.cn/example/",
                pattern="hsos_fd_CR{cr}.fits",
                overwrite=False,
                list_available=False,
            )
            with patch(
                "hsos_pipeline.download_hsos_synoptic.available_files",
                side_effect=AssertionError("remote listing should not be requested"),
            ):
                self.assertEqual(download_crs(args), [expected])
