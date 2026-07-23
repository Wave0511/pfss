import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pfss_pipeline.cli import build_parser
from pfss_pipeline.sources import hsos
from hsos_pipeline.run_hsos_pipeline import build_parser as build_direct_hsos_parser


class RecordingContext:
    def __init__(self, root: Path, steps: set[str]):
        self.cr = 2144
        self.project_root = root
        self.downloads_dir = root / "downloads"
        self.outputs_dir = root / "outputs"
        self.steps = steps
        self.commands = []

    def run(self, source, step, command, log_name):
        self.commands.append((source, step, command, log_name))


class OfficialHsosSourceTests(unittest.TestCase):
    def test_unified_cli_defaults_to_official_synoptic_input(self):
        args = build_parser().parse_args(["run", "--source", "hsos", "--cr", "2144"])
        self.assertEqual(args.hsos_input, "synoptic")

    def test_direct_official_pipeline_defaults_to_common_longitude_orientation(self):
        args = build_direct_hsos_parser().parse_args(["--map", "hsos_fd_CR2144.fits"])
        self.assertFalse(args.level1_no_hsos_lon_flip)

    def test_official_route_uses_synoptic_downloader_and_direct_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            official = root / "downloads" / "hsos_synoptic" / "hsos_fd_CR2144.fits"
            official.parent.mkdir(parents=True)
            official.touch()
            ctx = RecordingContext(root, {"download", "run"})
            args = SimpleNamespace(
                hsos_input="synoptic",
                skip_sphere=True,
                skip_field_lines=True,
                level1_nlat=360,
                level1_nlon=720,
                level1_vabs=25.0,
                skip_level1_png=False,
                nrho=40,
                rss=2.5,
                nseeds=1200,
                seed_mode="balanced",
                max_steps=6000,
            )

            hsos.run(ctx, args)

            self.assertIn("download_hsos_synoptic.py", ctx.commands[0][2][1])
            self.assertIn("run_hsos_pipeline.py", ctx.commands[1][2][1])
            self.assertIn(str(official), ctx.commands[1][2])


if __name__ == "__main__":
    unittest.main()
