# -*- coding: utf-8 -*-
"""HSOS adapter for the unified PFSS controller."""

from __future__ import annotations

from pathlib import Path

from pfss_pipeline.runner import RunContext, python_cmd


def run(ctx: RunContext, args) -> None:
    source = "hsos"
    download_dir = ctx.downloads_dir / "hsos_full_disk"
    output_dir = ctx.outputs_dir / source
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "download" in ctx.steps:
        cmd = python_cmd(
            ctx.project_root / "hsos_pipeline" / "download_hsos_full_disk_magnetogram.py",
            "--cr",
            ctx.cr,
            "--out",
            download_dir,
            "--kind",
            args.hsos_kind,
        )
        if args.hsos_max_per_day:
            cmd.extend(["--max_per_day", args.hsos_max_per_day])
        ctx.run(source, "download", cmd, "hsos_download.log")

    if "run" in ctx.steps:
        hmi_ref = args.hsos_hmi_reference or args.hmi_map
        if not hmi_ref:
            default_hmi = ctx.outputs_dir / "hmi" / "fits"
            candidates = sorted(default_hmi.glob("hmi.synoptic_mr_polfil_720s*.fits"))
            if candidates:
                hmi_ref = str(candidates[0])
        if not hmi_ref:
            raise ValueError("HSOS run requires --hsos-hmi-reference or --hmi-map.")

        cmd = python_cmd(
            ctx.project_root / "hsos_pipeline" / "run_hsos_full_disk_pipeline.py",
            "--input_dir",
            download_dir,
            "--hmi",
            Path(hmi_ref),
            "--work_dir",
            output_dir,
            "--cr",
            ctx.cr,
            "--mode",
            args.hsos_mode,
            "--product",
            args.hsos_product,
        )
        if args.skip_sphere:
            cmd.append("--skip_sphere")
        if args.skip_field_lines:
            cmd.append("--skip_field_lines")
        cmd.extend(_level1_args(args))
        cmd.extend(_pfss_args(args))
        ctx.run(source, "run", cmd, "hsos_pipeline.log")


def _pfss_args(args) -> list[str]:
    return [
        "--nrho",
        str(args.nrho),
        "--rss",
        str(args.rss),
        "--nseeds",
        str(args.nseeds),
        "--seed_mode",
        args.seed_mode,
        "--max_steps",
        str(args.max_steps),
    ]


def _level1_args(args) -> list[str]:
    values = [
        "--level1_nlat",
        str(args.level1_nlat),
        "--level1_nlon",
        str(args.level1_nlon),
        "--level1_vabs",
        str(args.level1_vabs),
    ]
    if args.skip_level1_png:
        values.append("--skip_level1_png")
    return values
