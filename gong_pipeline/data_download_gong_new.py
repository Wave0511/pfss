# -*- coding: utf-8 -*-
"""Download GONG mrzqs synoptic maps for one Carrington rotation."""

from __future__ import annotations

import argparse
import gzip
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import requests
from bs4 import BeautifulSoup
from sunpy.coordinates import sun as suncoord


URL_HEAD = "https://gong2.nso.edu/oQR/"
PRODUCT = "zqs"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_timestamp_from_filename(name: str):
    match = re.search(r"mrzqs(\d{6})t(\d{4})", name)
    if not match:
        return None

    yy = int(match.group(1)[:2])
    mm = int(match.group(1)[2:4])
    dd = int(match.group(1)[4:6])
    hh = int(match.group(2)[:2])
    minute = int(match.group(2)[2:4])
    year = 2000 + yy if yy < 70 else 1900 + yy
    try:
        return datetime(year, mm, dd, hh, minute, tzinfo=timezone.utc)
    except ValueError:
        return None


def month_iter(start_dt: datetime, end_dt: datetime):
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    last = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur <= last:
        yield cur.year, cur.month
        nxt = cur + timedelta(days=32)
        cur = datetime(nxt.year, nxt.month, 1, tzinfo=timezone.utc)


def requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "gong-cr-downloader/1.0 (+https://gong2.nso.edu)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )
    return session


def download_and_extract(session: requests.Session, url: str, path_file: str) -> None:
    try:
        ensure_dir(os.path.dirname(path_file))
        path_unzip = path_file[:-3] if path_file.endswith(".gz") else path_file
        if os.path.exists(path_unzip):
            print(f"SKIP(fits-exists): {path_unzip}")
            return

        if not os.path.exists(path_file):
            with session.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with open(path_file, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 15):
                        if chunk:
                            handle.write(chunk)

        if path_file.endswith(".gz"):
            with gzip.open(path_file, "rb") as src, open(path_unzip, "wb") as dst:
                dst.write(src.read())
        print(f"DOWNLOADED: {path_unzip}")
    except Exception as exc:
        print(f"[ERROR] {url} -> {exc}")


def process_day_dir(
    session: requests.Session,
    cr_start: datetime,
    cr_end: datetime,
    year: int,
    month: int,
    day_href: str,
    out_root: str,
    futures: list,
    executor: ThreadPoolExecutor,
    max_files: int = 0,
) -> None:
    if not re.match(r"^mrzqs\d{6}/$", day_href):
        return

    yymmdd = day_href[5:11]
    day_ts = parse_timestamp_from_filename(f"mrzqs{yymmdd}t0000")
    if day_ts is None:
        return
    if not (cr_start.date() <= day_ts.date() <= cr_end.date()):
        return

    url_day = f"{URL_HEAD}{PRODUCT}/{year:04d}{month:02d}/{day_href}"
    try:
        response = session.get(url_day, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
    except Exception as exc:
        print(f"[WARN] open {url_day} failed: {exc}")
        return

    for anchor in soup.find_all("a"):
        href = anchor.get("href", "")
        if not href.endswith(".fits.gz"):
            continue
        file_ts = parse_timestamp_from_filename(href)
        if file_ts is None:
            continue
        if not (cr_start <= file_ts < cr_end):
            continue
        if max_files and len(futures) >= max_files:
            return

        url = url_day + href
        path = os.path.join(out_root, PRODUCT, f"{year:04d}{month:02d}", day_href)
        path_file = os.path.join(path, href)
        if not os.path.exists(path_file[:-3]) and not os.path.exists(path_file):
            futures.append(executor.submit(download_and_extract, session, url, path_file))


def main_for_cr(cr_number: int, out_dir: str = "data/gong", max_workers: int = 8, max_files: int = 0) -> None:
    t_start = suncoord.carrington_rotation_time(cr_number)
    t_end = suncoord.carrington_rotation_time(cr_number + 1)
    cr_start = t_start.to_datetime(timezone=timezone.utc)
    cr_end = t_end.to_datetime(timezone=timezone.utc)
    print(f"[CR] {cr_number}: {cr_start} -> {cr_end} (UTC)")

    session = requests_session()
    futures: list = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for year, month in month_iter(cr_start, cr_end):
            url_month = f"{URL_HEAD}{PRODUCT}/{year:04d}{month:02d}/"
            try:
                response = session.get(url_month, timeout=30)
                response.raise_for_status()
                soup = BeautifulSoup(response.content, "html.parser")
            except Exception as exc:
                print(f"[WARN] open {url_month} failed: {exc}")
                continue

            for anchor in soup.find_all("a"):
                href = anchor.get("href", "")
                if href.startswith("mrzqs"):
                    process_day_dir(
                        session,
                        cr_start,
                        cr_end,
                        year,
                        month,
                        href,
                        out_dir,
                        futures,
                        executor,
                        max_files=max_files,
                    )
                    if max_files and len(futures) >= max_files:
                        break

        for _ in as_completed(futures):
            pass

    print("Downloading finished.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GONG mrzqs synoptic maps for one Carrington rotation.")
    parser.add_argument("--cr", type=int, required=True, help="Carrington rotation number, e.g. 2200.")
    parser.add_argument("--out", type=str, default="data/gong", help="Output root folder.")
    parser.add_argument("--workers", type=int, default=8, help="Maximum concurrent downloads.")
    parser.add_argument("--max_files", type=int, default=0, help="Limit downloads for smoke tests; 0 means no limit.")
    args = parser.parse_args()
    main_for_cr(args.cr, args.out, args.workers, args.max_files)


if __name__ == "__main__":
    main()
