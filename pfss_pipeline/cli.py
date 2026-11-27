# -*- coding: utf-8 -*-
"""Unified command line entry point for PFSS2 pipelines."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from pfss_pipeline.products.runner import ProductRunConfig, run_publication_products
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
    run.add_argument("--neutral-radii", type=float, nargs="+", default=(1.0, 1.25, 1.5, 2.0, 2.5))
    run.add_argument("--neutral-sigma-cells", type=float, default=1.0)
    run.add_argument("--neutral-min-points", type=int, default=4)
    run.add_argument("--neutral-min-length-deg", type=float, default=1.0)
    run.add_argument(
        "--legacy-direct-products",
        action="store_true",
        help=(
            "Also run the historical source-specific PFSS/VTK exporters. The formal publication "
            "chain always reads Level 1 FITS and writes Level 2-4 under <out>/publication."
        ),
    )
    run.add_argument(
        "--skip_sphere",
        "--skip-sphere",
        dest="skip_sphere",
        action="store_true",
        help="Skip the historical direct sphere exporter when --legacy-direct-products is used.",
    )
    run.add_argument(
        "--skip_field_lines",
        "--skip-field-lines",
        dest="skip_field_lines",
        action="store_true",
        help="Skip the historical direct field-line exporter when --legacy-direct-products is used.",
    )
    run.add_argument(
        "--skip_figures",
        "--skip-figures",
        dest="skip_figures",
        action="store_true",
        help="Currently applies to HMI figures.",
    )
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
    run.add_argument("--gong-map", default=None, help="Explicit local GONG mrzqs FITS.")

    run.add_argument(
        "--hsos-input",
        choices=["synoptic", "full-disk"],
        default="synoptic",
        help=(
            "HSOS input route. The default synoptic route downloads the official "
            "hsos_fd_CR<cr>.fits product; full-disk explicitly enables raw-frame reconstruction."
        ),
    )
    run.add_argument(
        "--hsos-kind",
        choices=["c2", "c3", "al5", "all"],
        default="c2",
        help="Raw archive product used only with --hsos-input full-disk.",
    )
    run.add_argument("--hsos-max-per-day", type=int, default=0, help="Smoke-test limit for HSOS downloads.")
    run.add_argument("--hsos-mode", choices=["search", "fixed"], default="search")
    run.add_argument(
        "--hsos-product",
        choices=["raw", "smoothed", "calibrated"],
        default="raw",
        help="Raw reconstruction product used only with --hsos-input full-disk.",
    )
    run.add_argument("--hsos-hmi-reference", default=None, help="Explicit HMI reference FITS for HSOS composition.")
    run.add_argument("--hsos-map", default=None, help="Explicit local official HSOS synoptic FITS.")
    run.add_argument("--hsos-full-disk-dir", default=None, help="Explicit local HSOS full-disk directory.")

    batch = sub.add_parser("batch", help="Run a sequential multi-rotation publication batch from JSON config.")
    batch.add_argument("--config", required=True, help="Dual-rotation JSON configuration file.")
    batch.add_argument("--out", default=None, help="Override the batch output directory.")
    fieldlines = sub.add_parser("fieldlines", help="Selected G4 shared-low-order field-line workflow (default), without overwriting historical products.")
    fieldlines.add_argument("--config", default=str(Path(__file__).resolve().parent / "configs/shared_loworder_cr2200_cr2284.json"))
    fieldlines.add_argument("--out")
    fieldlines.add_argument("--mode", choices=("shared-loworder", "independent"), default="shared-loworder")
    fieldlines.add_argument("--prepare-only", action="store_true")
    fieldlines.add_argument("--no-render", action="store_true")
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

    # Source pipelines own ingestion and Level 1 construction. Their older PFSS/VTK
    # exporters remain available only as an explicit compatibility route.
    if not args.legacy_direct_products:
        args.skip_sphere = True
        args.skip_field_lines = True

    adapters = {"hmi": hmi.run, "gong": gong.run, "hsos": hsos.run}
    publication_manifest = None
    try:
        for source in sources:
            adapters[source](ctx, args)

        if "run" in ctx.steps:
            level1_paths = [
                ctx.outputs_dir
                / source
                / "level1"
                / f"CR{ctx.cr}_{source.upper()}_level1_standardized_br.fits"
                for source in sources
            ]
            missing = [str(path) for path in level1_paths if not path.exists()]
            if missing:
                raise FileNotFoundError(
                    "Formal product generation requires every selected Level 1 FITS; missing: "
                    + ", ".join(missing)
                )
            publication_manifest = run_publication_products(
                level1_paths,
                ProductRunConfig(
                    output_dir=ctx.out_dir / "publication",
                    nrho=int(args.nrho),
                    rss=float(args.rss),
                    nseeds=int(args.nseeds),
                    seed_mode=args.seed_mode,
                    random_seed=2026,
                    max_steps=int(args.max_steps),
                    keep_ambiguous=True,
                    cross_source=len(level1_paths) > 1,
                    neutral_line_radii_rsun=tuple(float(value) for value in args.neutral_radii),
                    neutral_line_sigma_cells=float(args.neutral_sigma_cells),
                    neutral_line_minimum_points=int(args.neutral_min_points),
                    neutral_line_minimum_length_deg=float(args.neutral_min_length_deg),
                ),
            )
    finally:
        manifest = ctx.write_manifest(
            sources,
            extra={
                "formal_product_chain": "Level 1 FITS -> Level 2 PFSS -> Level 3 VTP -> Level 4 diagnostics",
                "publication_manifest": str(publication_manifest) if publication_manifest else None,
                "legacy_direct_products": bool(args.legacy_direct_products),
            },
        )
        print(f"[manifest] {manifest}")

    print("[done] unified PFSS run completed")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        run_command(args)
    elif args.command == "batch":
        from pfss_pipeline.batch import run_batch

        run_batch(args.config, args.out)
    elif args.command == "fieldlines":
        from pfss_pipeline.constrained_fieldlines import run

        run(args.config, args.out, args.mode, args.prepare_only, not args.no_render)


if __name__ == "__main__":
    main()
