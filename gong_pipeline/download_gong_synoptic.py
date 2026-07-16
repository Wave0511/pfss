# -*- coding: utf-8 -*-
r"""
Download GONG mrzqs synoptic magnetograms by Carrington rotation.

This is a small pipeline-folder wrapper around the project-level
data_download_gong_new.py downloader.

Examples:
    python gong_pipeline\download_gong_synoptic.py --cr 2200 --out gong
    python gong_pipeline\download_gong_synoptic.py --start_cr 2200 --end_cr 2203 --out gong
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GONG_DOWNLOADER_PATH = Path(__file__).resolve().parent / "data_download_gong_new.py"


def _load_module(module_name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required script not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iter_crs(args) -> list[int]:
    values: list[int] = []
    if args.cr:
        values.extend(args.cr)
    if args.start_cr is not None or args.end_cr is not None:
        if args.start_cr is None or args.end_cr is None:
            raise ValueError("--start_cr and --end_cr must be used together.")
        if args.end_cr < args.start_cr:
            raise ValueError("--end_cr must be greater than or equal to --start_cr.")
        values.extend(range(args.start_cr, args.end_cr + 1))
    if not values:
        raise ValueError("Specify at least one --cr or a --start_cr/--end_cr range.")
    return sorted(set(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download GONG mrzqs synoptic FITS files by Carrington rotation.")
    parser.add_argument("--cr", type=int, action="append", help="Carrington rotation number. Can be repeated.")
    parser.add_argument("--start_cr", type=int, help="First Carrington rotation number for a range.")
    parser.add_argument("--end_cr", type=int, help="Last Carrington rotation number for a range.")
    parser.add_argument("--out", default="gong", help="Output root folder.")
    parser.add_argument("--workers", type=int, default=8, help="Maximum concurrent downloads per CR.")
    parser.add_argument("--max_files", type=int, default=0, help="Limit files per CR for smoke tests; 0 means no limit.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    downloader = _load_module("gong_downloader_pipeline_wrapper", GONG_DOWNLOADER_PATH)

    for cr in iter_crs(args):
        print("=" * 80)
        print(f"[GONG] Download CR{cr}")
        print("=" * 80)
        downloader.main_for_cr(int(cr), str(args.out), int(args.workers), int(args.max_files))

    print("[DONE] GONG download requests completed.")


if __name__ == "__main__":
    main()
