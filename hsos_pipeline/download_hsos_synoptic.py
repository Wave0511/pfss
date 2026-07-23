# -*- coding: utf-8 -*-
"""
Download HSOS/Huairou synoptic magnetogram FITS files by Carrington rotation.

The files are public under the Huairou Solar Observing Station data directory:
    http://sun.bao.ac.cn/hsos_data/full_disk/magnetogram/synoptic/fits/

Example:
python hsos_pipeline\\download_hsos_synoptic.py --cr 2200 --out hsos_pipeline\\downloads\\synoptic

Example range:
python hsos_pipeline\\download_hsos_synoptic.py --start_cr 2200 --end_cr 2230
"""

from __future__ import annotations

import argparse
import warnings
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from urllib3.exceptions import InsecureRequestWarning


DEFAULT_BASE_URL = "http://sun.bao.ac.cn/hsos_data/full_disk/magnetogram/synoptic/fits/"
OFFICIAL_HSOS_HOSTS = {"sun.bao.ac.cn", "sun10.bao.ac.cn"}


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


def official_get(session: requests.Session, url: str, **kwargs) -> requests.Response:
    """GET an official HSOS URL, retrying only its known TLS-incompatible hosts."""
    try:
        return session.get(url, **kwargs)
    except requests.exceptions.SSLError:
        host = (urlparse(url).hostname or "").lower()
        if host not in OFFICIAL_HSOS_HOSTS:
            raise
        print(f"[WARN] TLS verification failed for official HSOS host {host}; retrying without verification.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            return session.get(url, verify=False, **kwargs)


def available_files(session: requests.Session, base_url: str) -> dict[int, str]:
    response = official_get(session, base_url.rstrip("/") + "/", timeout=30)
    response.raise_for_status()
    parser = LinkParser()
    parser.feed(response.text)

    found: dict[int, str] = {}
    for href in parser.links:
        name = Path(href).name
        if not name.lower().endswith((".fits", ".fits.gz")):
            continue
        marker = "CR"
        if marker not in name:
            continue
        try:
            cr_text = name.split(marker, 1)[1].split(".", 1)[0]
            found[int(cr_text)] = href
        except ValueError:
            continue
    return found


def download_file(session: requests.Session, url: str, out_path: Path, overwrite: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        print(f"[SKIP] {out_path}")
        return out_path

    print(f"[GET] {url}")
    with official_get(session, url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(out_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    print(f"[SAVE] {out_path}")
    return out_path


def download_crs(args) -> list[Path]:
    session = requests.Session()
    session.headers.update({"User-Agent": "pfss2-hsos-downloader/1.0"})
    out_dir = Path(args.out)
    saved: list[Path] = []
    requested_crs = iter_crs(args) if not args.list_available or args.cr or args.start_cr is not None else []

    if requested_crs and not args.overwrite and not args.list_available:
        existing = [out_dir / args.pattern.format(cr=cr) for cr in requested_crs]
        if all(path.exists() for path in existing):
            for path in existing:
                print(f"[SKIP] {path}")
            print(f"[DONE] downloaded/existing files: {len(existing)}")
            return existing

    index = available_files(session, args.base_url)

    if args.list_available:
        if not index:
            print("[INFO] no FITS files listed by the server.")
        for cr, href in sorted(index.items()):
            print(f"CR{cr}: {Path(href).name}")
        if not (args.cr or args.start_cr is not None or args.end_cr is not None):
            return saved

    for cr in requested_crs or iter_crs(args):
        href = index.get(cr) or args.pattern.format(cr=cr)
        name = Path(href).name
        url = urljoin(args.base_url.rstrip("/") + "/", href)
        out_path = out_dir / name
        try:
            saved.append(download_file(session, url, out_path, overwrite=args.overwrite))
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            print(f"[WARN] CR{cr} not downloaded, HTTP {status}: {url}")
        except requests.RequestException as exc:
            print(f"[WARN] CR{cr} not downloaded: {exc}")

    print(f"[DONE] downloaded/existing files: {len(saved)}")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download HSOS synoptic magnetogram FITS files.")
    parser.add_argument("--cr", type=int, action="append", help="Carrington rotation number. Can be repeated.")
    parser.add_argument("--start_cr", type=int, help="First Carrington rotation number for a range.")
    parser.add_argument("--end_cr", type=int, help="Last Carrington rotation number for a range.")
    parser.add_argument("--out", default="hsos_pipeline/downloads/synoptic", help="Output directory.")
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL, help="Base directory URL.")
    parser.add_argument("--pattern", default="hsos_fd_CR{cr}.fits", help="Filename pattern; {cr} is required.")
    parser.add_argument("--list_available", action="store_true", help="List FITS files advertised by the server.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    download_crs(args)


if __name__ == "__main__":
    main()
