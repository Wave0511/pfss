# -*- coding: utf-8 -*-
"""Unified command line entry point for PFSS2 pipelines."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from pfss_pipeline.runner import PROJECT_ROOT, RunContext, parse_steps
from pfss_pipeline.sources import gong, hmi, hsos


SOURCE_ORDER = ["hmi", "gong", "hsos"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified controller for HMI, GONG, and HSOS PFSS pipelines.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run one or more PFSS source pipelines.")
    run.add_argument("--source", choices=["hmi", "gong", "hsos", "all"], default="all")
    run.add_argument("--cr", type=int, required=True, help="Carrington rotation number.")
    run.add_argument("--out", default=None, help="Batch output directory.")
    run.add_argument(
        "--steps",
        default="download,run",
        help="Comma-separated steps. Use download,run or download only. Default: download,run.",
    )

    run.add_argument("--workers", type=int, default=8, help="Downloader workers for sources that support it.")

    run.add_argument("--nrho", type=int, default=40)
    run.add_argument("--rss", type=float, default=2.5)
    run.add_argument("--nseeds", type=int, default=1200)
    run.add_argument("--seed_mode", choices=["grid", "random", "balanced"], default="balanced")
    run.add_argument("--max_steps", type=int, default=6000)
    run.add_argument("--skip_sphere", action="store_true")
    run.add_argument("--skip_field_lines", action="store_true")
    run.add_argument("--skip_figures", action="store_true", help="Currently applies to HMI figures.")
    run.add_argument("--level1-nlat", dest="level1_nlat", type=int, default=360)
    run.add_argument("--level1-nlon", dest="level1_nlon", type=int, default=720)
    run.add_argument("--level1-vabs", dest="level1_vabs", type=float, default=25.0)
    run.add_argument("--skip-level1-png", dest="skip_level1_png", action="store_true")

    run.add_argument("--hmi-map", default=None, help="Local HMI polfil FITS used by HMI and, by default, HSOS.")
    run.add_argument("--hmi-email", default=os.environ.get("JSOC_EMAIL"), help="JSOC email for HMI Fido downloads.")
    run.add_argument("--hmi-series", default="hmi.synoptic_mr_polfil_720s")
    run.add_argument(
        "--hmi-download-method",
        choices=["none", "fido", "direct"],
        default="none",
        help="HMI download method for the download step. Use fido for formal polfil data.",
    )
    run.add_argument("--hmi-run-download", action="store_true", help="Pass --download to run_hmi_pipeline.py.")
    run.add_argument("--hmi-no-pfss-downsample", action="store_true")

    run.add_argument("--gong-max-files", type=int, default=0, help="Smoke-test limit for GONG downloads.")

    run.add_argument("--hsos-kind", choices=["c2", "c3", "all"], default="c2")
    run.add_argument("--hsos-max-per-day", type=int, default=0, help="Smoke-test limit for HSOS downloads.")
    run.add_argument("--hsos-mode", choices=["search", "fixed"], default="search")
    run.add_argument("--hsos-product", choices=["raw", "smoothed", "calibrated"], default="calibrated")
    run.add_argument("--hsos-hmi-reference", default=None, help="Explicit HMI reference FITS for HSOS composition.")
    return parser


def default_out_dir(cr: int) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "runs" / f"cr{int(cr)}_{stamp}"


def selected_sources(value: str) -> list[str]:
    if value == "all":
        return SOURCE_ORDER.copy()
    return [value]


def run_command(args) -> None:
    sources = selected_sources(args.source)
    out_dir = Path(args.out) if args.out else default_out_dir(args.cr)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    ctx = RunContext(cr=int(args.cr), out_dir=out_dir, steps=parse_steps(args.steps))
    ctx.prepare_dirs()

    adapters = {"hmi": hmi.run, "gong": gong.run, "hsos": hsos.run}
    try:
        for source in sources:
            adapters[source](ctx, args)
    finally:
        manifest = ctx.write_manifest(sources)
        print(f"[manifest] {manifest}")

    print("[done] unified PFSS run completed")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        run_command(args)


if __name__ == "__main__":
    main()
