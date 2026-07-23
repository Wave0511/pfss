# -*- coding: utf-8 -*-
r"""
Download HSOS raw full-disk magnetogram files by Carrington rotation or date range.

Use this when you want to reproduce the older HSOS workflow:

    HSOS raw full-disk FIT(S)
      -> split/fix raw frames if needed
      -> compose Carrington synoptic map
      -> PFSS / VTK

The direct HSOS synoptic downloader is kept separately as:
    hsos_pipeline\download_hsos_synoptic.py

Examples:
    python hsos_pipeline\download_hsos_full_disk_magnetogram.py --cr 2200 --kind c2
    python hsos_pipeline\download_hsos_full_disk_magnetogram.py --start_cr 2200 --end_cr 2203 --kind c2
    python hsos_pipeline\download_hsos_full_disk_magnetogram.py --start 2018-01-27 --end 2018-02-23 --kind c2
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests
from sunpy.coordinates import sun as suncoord


DEFAULT_BASE_URL = "https://sun.bao.ac.cn/hsos_data/full_disk/magnetogram/"


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value.strip())


def parse_date(value: str) -> dt.date:
    return dt.datetime.strptime(value, "%Y-%m-%d").date()


def iter_dates(start: dt.date, end: dt.date):
    cur = start
    one_day = dt.timedelta(days=1)
    while cur <= end:
        yield cur
        cur += one_day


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
    return sorted(set(values))


def carrington_date_window(cr: int) -> tuple[dt.date, dt.date]:
    start = suncoord.carrington_rotation_time(int(cr)).to_datetime()
    end = suncoord.carrington_rotation_time(int(cr) + 1).to_datetime()
    return start.date(), end.date()


def resolve_date_range(args) -> tuple[dt.date, dt.date]:
    cr_values = iter_crs(args)
    has_dates = bool(args.start or args.end)

    if cr_values and has_dates:
        raise ValueError("Use either --cr/--start_cr/--end_cr or --start/--end, not both.")

    if cr_values:
        windows = [carrington_date_window(cr) for cr in cr_values]
        start = min(item[0] for item in windows)
        end = max(item[1] for item in windows)
        print(f"[CR] {cr_values[0]}..{cr_values[-1]} date window: {start} -> {end}")
        return start, end

    if args.start and args.end:
        start = parse_date(args.start)
        end = parse_date(args.end)
        if end < start:
            raise ValueError("--end must be greater than or equal to --start.")
        return start, end

    raise ValueError("Specify --cr, --start_cr/--end_cr, or --start/--end.")


def page_links(session: requests.Session, url: str) -> list[str]:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    parser = LinkParser()
    parser.feed(response.text)
    return [href for href in parser.links if href not in (".", "..", "./", "../")]


def filter_fits_links(links: list[str], kind: str) -> list[str]:
    fits_links = [x for x in links if x.lower().endswith((".fits", ".fits.gz", ".fit", ".fit.gz"))]
    if kind == "all":
        return fits_links
    if kind == "c2":
        return [x for x in fits_links if re.search(r"C2\.fit(?:s)?(?:\.gz)?$", x, re.IGNORECASE)]
    if kind == "c3":
        return [x for x in fits_links if re.search(r"C3\.fit(?:s)?(?:\.gz)?$", x, re.IGNORECASE)]
    if kind == "al5":
        return [x for x in fits_links if re.search(r"P00AL5\.fit(?:s)?(?:\.gz)?$", x, re.IGNORECASE)]
    raise ValueError(f"Unknown kind: {kind}")


def download_file(session: requests.Session, url: str, out_path: Path, overwrite: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        print(f"[SKIP] {out_path}")
        return out_path

    print(f"[GET] {url}")
    with session.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(out_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    print(f"[SAVE] {out_path}")
    return out_path


def maybe_extract_gzip(path: Path, keep_gz: bool = False, overwrite: bool = False) -> Path:
    if path.suffix.lower() != ".gz":
        return path
    target = path.with_suffix("")
    if target.exists() and not overwrite:
        return target
    with gzip.open(path, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read())
    print(f"[UNZIP] {target}")
    if not keep_gz:
        path.unlink()
    return target


def download_range(args) -> list[Path]:
    session = requests.Session()
    session.headers.update({"User-Agent": "pfss2-hsos-full-disk-downloader/1.0"})

    start, end = resolve_date_range(args)
    out_root = Path(args.out)
    saved: list[Path] = []

    for day in iter_dates(start, end):
        day_url = urljoin(args.base_url.rstrip("/") + "/", f"{day:%Y/%m/%d}/")
        rel_dir = Path(f"{day:%Y}") / f"{day:%m}" / f"{day:%d}"
        try:
            links = filter_fits_links(page_links(session, day_url), args.kind)
        except Exception as exc:
            print(f"[WARN] cannot list {day_url}: {exc}")
            continue

        if args.max_per_day and len(links) > args.max_per_day:
            links = links[: args.max_per_day]

        for href in links:
            file_url = urljoin(day_url, href)
            out_path = out_root / rel_dir / Path(href).name
            saved_path = download_file(session, file_url, out_path, overwrite=args.overwrite)
            saved.append(maybe_extract_gzip(saved_path, keep_gz=args.keep_gz, overwrite=args.overwrite))

    print(f"[DONE] downloaded/extracted HSOS full-disk files: {len(saved)}")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download HSOS raw full-disk magnetogram FITS files.")
    parser.add_argument("--cr", type=int, action="append", help="Carrington rotation number. Can be repeated.")
    parser.add_argument("--start_cr", type=int, help="First Carrington rotation number for a range.")
    parser.add_argument("--end_cr", type=int, help="Last Carrington rotation number for a range.")
    parser.add_argument("--start", help="Start date, YYYY-MM-DD. Alternative to --cr.")
    parser.add_argument("--end", help="End date, YYYY-MM-DD. Alternative to --cr.")
    parser.add_argument("--out", default="hsos_pipeline/downloads/full_disk", help="Output directory.")
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL, help="Base directory URL.")
    parser.add_argument(
        "--kind",
        choices=["c2", "c3", "al5", "all"],
        default="c2",
        help="Which FITS product suffix to download. Use al5 for older P00AL5.fit archives such as CR2144.",
    )
    parser.add_argument("--max_per_day", type=int, default=0, help="Limit files per day; 0 means no limit.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    parser.add_argument("--keep_gz", action="store_true", help="Keep .gz files after extraction.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    download_range(args)


if __name__ == "__main__":
    main()
