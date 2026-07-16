# gong_cr_downloader.py
import os
import re
import gzip
import math
import errno
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

# —— 依赖 SunPy/astropy 来精确计算 CR 起止时间 ——
from astropy.time import Time
from sunpy.coordinates import sun as suncoord  # carrington_rotation_time

#python data_download_gong_new.py --cr 2200 --out gong --workers 8

URL_HEAD = "https://gong2.nso.edu/oQR/"
PRODUCT = "zqs"  # HU ZPC（mrzqs）同一树下

def ensure_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise

def parse_timestamp_from_filename(name: str):
    """
    解析 'mrzqsYYMMDDtHHMM...' → 返回 UTC datetime
    例：mrzqs190310t0014c2215_333.fits.gz
    """
    m = re.search(r"mrzqs(\d{6})t(\d{4})", name)
    if not m:
        return None
    yy, mm, dd = int(m.group(1)[:2]), int(m.group(1)[2:4]), int(m.group(1)[4:6])
    hh, minu = int(m.group(2)[:2]), int(m.group(2)[2:4])
    year = 2000 + yy if yy < 70 else 1900 + yy  # 粗略规则，足以覆盖 2000 年后数据
    try:
        return datetime(year, mm, dd, hh, minu, tzinfo=timezone.utc)
    except ValueError:
        return None

def month_iter(start_dt: datetime, end_dt: datetime):
    """从 start 当月 1 号开始，逐月直到覆盖 end_dt（包含 end 所在月）。"""
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    last = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur <= last:
        yield cur.year, cur.month
        # 加 32 天再回到 1 号，稳健地跨月
        nxt = cur + timedelta(days=32)
        cur = datetime(nxt.year, nxt.month, 1, tzinfo=timezone.utc)

def requests_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": "gong-cr-downloader/1.0 (+https://gong2.nso.edu)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    s.timeout = 30
    return s

def download_and_extract(session: requests.Session, url2: str, path_file: str):
    try:
        ensure_dir(os.path.dirname(path_file))
        # 若 .fits 已存在就跳过；若 .gz 存在且 .fits 不在，则只解压
        path_unzip = path_file[:-3] if path_file.endswith(".gz") else path_file
        if os.path.exists(path_unzip):
            print(f"SKIP(fits-exists): {path_unzip}")
            return

        if not os.path.exists(path_file):
            with session.get(url2, stream=True) as r2:
                r2.raise_for_status()
                with open(path_file, "wb") as f:
                    for chunk in r2.iter_content(chunk_size=1 << 15):
                        if chunk:
                            f.write(chunk)

        with gzip.open(path_file, "rb") as gf, open(path_unzip, "wb") as out:
            out.write(gf.read())
        print(f"DOWNLOADED: {path_unzip}")
    except Exception as e:
        print(f"[ERROR] {url2} → {e}")

def process_day_dir(session: requests.Session, cr_start: datetime, cr_end: datetime,
                    year: int, month: int, day_href: str, out_root: str, futures, executor,
                    max_files: int = 0):
    # 目录名形如 'mrzqsYYMMDD/'
    if not re.match(r"^mrzqs\d{6}/$", day_href):
        return
    yymmdd = day_href[5:11]
    day_ts = parse_timestamp_from_filename(f"mrzqs{yymmdd}t0000")
    if day_ts is None:
        return
    # 目录这一天和 CR 是否相交（当天任何时刻在窗口内就继续）
    if not (cr_start.date() <= day_ts.date() <= cr_end.date()):
        return

    url_day = f"{URL_HEAD}{PRODUCT}/{year:04d}{month:02d}/{day_href}"
    try:
        r1 = session.get(url_day)
        r1.raise_for_status()
        soup1 = BeautifulSoup(r1.content, "html.parser")
    except Exception as e:
        print(f"[WARN] open {url_day} failed: {e}")
        return

    for a in soup1.find_all("a"):
        href = a.get("href", "")
        if not href.endswith(".fits.gz"):
            continue
        file_ts = parse_timestamp_from_filename(href)
        if file_ts is None:
            continue
        if not (cr_start <= file_ts < cr_end):
            continue  # 精确到分钟过滤
        if max_files and len(futures) >= max_files:
            return
        url2 = url_day + href
        path = os.path.join(out_root, PRODUCT, f"{year:04d}{month:02d}", day_href)
        path_file = os.path.join(path, href)
        if not os.path.exists(path_file[:-3]) and not os.path.exists(path_file):
            futures.append(executor.submit(download_and_extract, session, url2, path_file))

def main_for_cr(cr_number: int, out_dir: str = "data/gong", max_workers: int = 8, max_files: int = 0):
    # 1) 用 SunPy 计算 CR 起止（UTC）
    t_start = suncoord.carrington_rotation_time(cr_number)
    t_end   = suncoord.carrington_rotation_time(cr_number + 1)
    cr_start = t_start.to_datetime(timezone=timezone.utc)
    cr_end   = t_end.to_datetime(timezone=timezone.utc)
    print(f"[CR] {cr_number}: {cr_start}  →  {cr_end}  (UTC)")

    sess = requests_session()

    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for year, month in month_iter(cr_start, cr_end):
            url_month = f"{URL_HEAD}{PRODUCT}/{year:04d}{month:02d}/"
            try:
                r0 = sess.get(url_month)
                r0.raise_for_status()
                soup0 = BeautifulSoup(r0.content, "html.parser")
            except Exception as e:
                print(f"[WARN] open {url_month} failed: {e}")
                continue

            for a in soup0.find_all("a"):
                href = a.get("href", "")
                if href.startswith("mrzqs"):
                    process_day_dir(sess, cr_start, cr_end, year, month, href, out_dir, futures, executor, max_files=max_files)
                    if max_files and len(futures) >= max_files:
                        break

        for _ in as_completed(futures):
            pass

    print("Downloading finished.")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Download GONG mrzqs synoptic maps for ONE Carrington rotation.")
    p.add_argument("--cr", type=int, required=True, help="Carrington rotation number, e.g. 2303")
    p.add_argument("--out", type=str, default="data/gong", help="output root folder")
    p.add_argument("--workers", type=int, default=8, help="max concurrent downloads")
    p.add_argument("--max_files", type=int, default=0, help="limit downloaded files for smoke tests; 0 means no limit")
    args = p.parse_args()
    main_for_cr(args.cr, args.out, args.workers, args.max_files)
