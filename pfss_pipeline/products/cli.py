"""Command-line interface for Level 2-4 publication products."""

from __future__ import annotations

import argparse
from pathlib import Path

from .runner import ProductRunConfig, run_publication_products


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read one or more formal Level 1 FITS maps and generate Level 2 complete PFSS fields, "
            "Level 3 VTK products, and Level 4 diagnostics without changing source pipelines."
        )
    )
    parser.add_argument(
        "--level1",
        action="append",
        required=True,
        metavar="FITS",
        help="Formal Level 1 FITS. Repeat for HMI, GONG, and HSOS; source and CR are read from the header.",
    )
    parser.add_argument("--out", required=True, help="Output directory for Level 2-4 products.")
    parser.add_argument("--nrho", type=int, default=40, help="PFSS radial cells.")
    parser.add_argument("--rss", type=float, default=2.5, help="Source-surface radius in solar radii.")
    parser.add_argument("--nseeds", type=int, default=1200, help="Field-line seed count.")
    parser.add_argument("--seed-mode", choices=("grid", "random", "balanced"), default="balanced")
    parser.add_argument("--random-seed", type=int, default=2026, help="Deterministic seed sampling and ODR sampling.")
    parser.add_argument("--max-steps", type=int, default=6000, help="Field-line tracer maximum steps.")
    parser.add_argument(
        "--drop-ambiguous",
        action="store_true",
        help="Exclude tracing-incomplete lines. Publication default retains and labels them.",
    )
    parser.add_argument("--calibration-block-lat", type=int, default=2, help="Level 1 latitude cells per ODR area average.")
    parser.add_argument("--calibration-block-lon", type=int, default=2, help="Level 1 longitude cells per ODR area average.")
    parser.add_argument("--calibration-clip-g", type=float, default=25.0, help="ODR sample |Br| limit; <=0 disables.")
    parser.add_argument("--calibration-lat-limit", type=float, default=60.0, help="ODR latitude limit in degrees.")
    parser.add_argument("--max-odr-points", type=int, default=100000)
    parser.add_argument("--skip-cross-source", action="store_true", help="Skip pairwise and HMI-reference diagnostics.")
    parser.add_argument(
        "--neutral-radii",
        type=float,
        nargs="+",
        default=(1.0, 1.25, 1.5, 2.0, 2.5),
        help="Radii in R_sun for Br=0 diagnostics; first must be 1.0 and last must equal --rss.",
    )
    parser.add_argument("--neutral-sigma-cells", type=float, default=1.0)
    parser.add_argument("--neutral-min-points", type=int, default=4)
    parser.add_argument("--neutral-min-length-deg", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ProductRunConfig(
        output_dir=Path(args.out),
        nrho=int(args.nrho),
        rss=float(args.rss),
        nseeds=int(args.nseeds),
        seed_mode=args.seed_mode,
        random_seed=int(args.random_seed),
        max_steps=int(args.max_steps) if args.max_steps is not None else None,
        keep_ambiguous=not bool(args.drop_ambiguous),
        calibration_block_lat=int(args.calibration_block_lat),
        calibration_block_lon=int(args.calibration_block_lon),
        calibration_clip_g=float(args.calibration_clip_g),
        calibration_latitude_limit_deg=float(args.calibration_lat_limit),
        max_odr_points=int(args.max_odr_points),
        cross_source=not bool(args.skip_cross_source),
        neutral_line_radii_rsun=tuple(float(value) for value in args.neutral_radii),
        neutral_line_sigma_cells=float(args.neutral_sigma_cells),
        neutral_line_minimum_points=int(args.neutral_min_points),
        neutral_line_minimum_length_deg=float(args.neutral_min_length_deg),
    )
    run_publication_products(args.level1, config)


if __name__ == "__main__":
    main()
