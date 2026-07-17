# -*- coding: utf-8 -*-
"""HMI adapter for the unified PFSS controller."""

from __future__ import annotations

from pathlib import Path

from pfss_pipeline.runner import RunContext, python_cmd


def run(ctx: RunContext, args) -> None:
    source = "hmi"
    download_dir = ctx.downloads_dir / source
    output_dir = ctx.outputs_dir / source
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    hmi_map = Path(args.hmi_map) if args.hmi_map else None

    if "download" in ctx.steps and args.hmi_download_method != "none":
        cmd = python_cmd(
            ctx.project_root / "hmi_pipeline" / "download_hmi_synoptic.py",
            "--cr",
            ctx.cr,
            "--out",
            download_dir,
            "--method",
            args.hmi_download_method,
        )
        if args.hmi_download_method == "fido":
            if not args.hmi_email:
                raise ValueError("HMI Fido download requires --hmi-email or JSOC_EMAIL.")
            cmd.extend(["--email", args.hmi_email, "--series", args.hmi_series])
        ctx.run(source, "download", cmd, "hmi_download.log")

    cmd = python_cmd(
        ctx.project_root / "hmi_pipeline" / "run_hmi_pipeline.py",
        "--work_dir",
        output_dir,
    )

    if hmi_map is not None:
        cmd.extend(["--map", str(hmi_map)])
    else:
        cmd.extend(["--cr", str(ctx.cr), "--hmi_root", str(download_dir)])
        if args.hmi_run_download:
            cmd.append("--download")
            if args.hmi_email:
                cmd.extend(["--email", args.hmi_email])

    if args.hmi_no_pfss_downsample:
        cmd.append("--no_pfss_downsample")
    if args.skip_figures:
        cmd.append("--skip_figures")
    if args.skip_sphere:
        cmd.append("--skip_sphere")
    if args.skip_field_lines:
        cmd.append("--skip_field_lines")

    cmd.extend(_level1_args(args))
    cmd.extend(_pfss_args(args))
    if "run" in ctx.steps:
        ctx.run(source, "run", cmd, "hmi_pipeline.log")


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
