# -*- coding: utf-8 -*-
r"""
Download HMI synoptic magnetograms by Carrington rotation.

Default source:
    Direct JSOC static URL template for HMI Synoptic_Mr files.

Optional source:
    JSOC/Fido series hmi.synoptic_mr_polfil_720s

Examples:
    python hmi_pipeline\download_hmi_synoptic.py --cr 2200
    python hmi_pipeline\download_hmi_synoptic.py --start_cr 2200 --end_cr 2203

For JSOC/Fido:
    python hmi_pipeline\download_hmi_synoptic.py --cr 2200 --method fido --email you@example.com
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests
from sunpy.coordinates import sun as suncoord


DEFAULT_SERIES = "hmi.synoptic_mr_polfil_720s"
DEFAULT_DIRECT_URL_TEMPLATE = "http://jsoc.stanford.edu/data/hmi/synoptic/hmi.Synoptic_Mr.{cr}.fits"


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


def carrington_time_window(cr: int):
    start = suncoord.carrington_rotation_time(int(cr))
    end = suncoord.carrington_rotation_time(int(cr) + 1)
    return start, end


def direct_filename_from_url(url: str, cr: int) -> str:
    name = Path(url.split("?", 1)[0]).name
    return name or f"hmi_synoptic_cr{int(cr)}.fits"


def download_file(url: str, out_path: Path, overwrite: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        print(f"[SKIP] {out_path}")
        return out_path

    print(f"[GET] {url}")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(out_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    print(f"[SAVE] {out_path}")
    return out_path


def download_cr_direct(cr: int, out_dir: Path, url_template: str, overwrite: bool = False):
    start, end = carrington_time_window(cr)
    print(f"[CR] {cr}: {start.isot} -> {end.isot}")
    url = url_template.format(cr=int(cr))
    out_path = out_dir / direct_filename_from_url(url, cr)
    return [download_file(url, out_path, overwrite=overwrite)]


def download_cr_fido(cr: int, out_dir: Path, email: str, series: str, overwrite: bool = False):
    from sunpy.net import Fido
    from sunpy.net import attrs as a

    start, end = carrington_time_window(cr)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CR] {cr}: {start.isot} -> {end.isot}")
    print(f"[JSOC] series={series}")

    os.environ["JSOC_EMAIL"] = email
    query = Fido.search(
        a.Time(start.isot, end.isot),
        a.jsoc.Series(series),
        a.jsoc.PrimeKey("CAR_ROT", int(cr)),
        a.jsoc.Notify(email),
    )

    if len(query) == 0:
        print(f"[WARN] No HMI files found for CR{cr}.")
        return []

    files = Fido.fetch(query, path=str(out_dir / "{file}"), overwrite=overwrite)
    saved = [Path(item) for item in files]
    for path in saved:
        print(f"[SAVE] {path}")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download HMI synoptic FITS files by Carrington rotation.")
    parser.add_argument("--cr", type=int, action="append", help="Carrington rotation number. Can be repeated.")
    parser.add_argument("--start_cr", type=int, help="First Carrington rotation number for a range.")
    parser.add_argument("--end_cr", type=int, help="Last Carrington rotation number for a range.")
    parser.add_argument("--out", default="hmi_pipeline/downloads/synoptic", help="Output directory.")
    parser.add_argument(
        "--method",
        choices=["direct", "fido"],
        default="direct",
        help="Download method. direct uses a static URL; fido queries JSOC.",
    )
    parser.add_argument("--direct_url_template", default=DEFAULT_DIRECT_URL_TEMPLATE, help="Direct URL template with {cr}.")
    parser.add_argument("--email", default=os.environ.get("JSOC_EMAIL"), help="JSOC notification email.")
    parser.add_argument("--series", default=DEFAULT_SERIES, help="JSOC series name.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.method == "fido" and not args.email:
        raise ValueError("Provide --email or set the JSOC_EMAIL environment variable.")

    all_saved: list[Path] = []
    for cr in iter_crs(args):
        if args.method == "direct":
            all_saved.extend(
                download_cr_direct(cr, Path(args.out), args.direct_url_template, overwrite=args.overwrite)
            )
        else:
            all_saved.extend(download_cr_fido(cr, Path(args.out), args.email, args.series, overwrite=args.overwrite))

    print(f"[DONE] downloaded/existing HMI files: {len(all_saved)}")


if __name__ == "__main__":
    main()
