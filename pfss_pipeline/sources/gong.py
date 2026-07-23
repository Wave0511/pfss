# -*- coding: utf-8 -*-
"""GONG adapter for the unified PFSS controller."""

from __future__ import annotations

from pathlib import Path

from pfss_pipeline.runner import RunContext, python_cmd


def run(ctx: RunContext, args) -> None:
    source = "gong"
    download_dir = ctx.downloads_dir / source
    output_dir = ctx.outputs_dir / source
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    gong_map = Path(args.gong_map) if getattr(args, "gong_map", None) else None

    if "download" in ctx.steps and gong_map is None:
        cmd = python_cmd(
            ctx.project_root / "gong_pipeline" / "download_gong_synoptic.py",
            "--cr",
            ctx.cr,
            "--out",
            download_dir,
            "--workers",
            args.workers,
        )
        if args.gong_max_files:
            cmd.extend(["--max_files", args.gong_max_files])
        ctx.run(source, "download", cmd, "gong_download.log")

    if "run" in ctx.steps:
        cmd = python_cmd(ctx.project_root / "gong_pipeline" / "run_gong_pipeline.py")
        if gong_map is not None:
            cmd.extend(["--map", str(gong_map)])
        else:
            cmd.extend(["--cr", str(ctx.cr), "--gong_root", str(download_dir)])
        cmd.extend(["--work_dir", str(output_dir)])
        if args.skip_sphere:
            cmd.append("--skip_sphere")
        if args.skip_field_lines:
            cmd.append("--skip_field_lines")
        cmd.extend(_level1_args(args))
        cmd.extend(_pfss_args(args))
        ctx.run(source, "run", cmd, "gong_pipeline.log")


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
