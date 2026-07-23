# -*- coding: utf-8 -*-
"""HSOS adapter for the unified PFSS controller."""

from __future__ import annotations

from pathlib import Path

from pfss_pipeline.runner import RunContext, python_cmd


def run(ctx: RunContext, args) -> None:
    if args.hsos_input == "synoptic":
        _run_official_synoptic(ctx, args)
        return
    _run_full_disk_reconstruction(ctx, args)


def _run_official_synoptic(ctx: RunContext, args) -> None:
    source = "hsos"
    download_dir = ctx.downloads_dir / "hsos_synoptic"
    output_dir = ctx.outputs_dir / source
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    explicit_map = Path(args.hsos_map) if getattr(args, "hsos_map", None) else None

    if "download" in ctx.steps and explicit_map is None:
        cmd = python_cmd(
            ctx.project_root / "hsos_pipeline" / "download_hsos_synoptic.py",
            "--cr",
            ctx.cr,
            "--out",
            download_dir,
        )
        ctx.run(source, "download", cmd, "hsos_download.log")

    if "run" in ctx.steps:
        official_map = explicit_map or download_dir / f"hsos_fd_CR{ctx.cr}.fits"
        if not official_map.exists():
            candidates = sorted(download_dir.glob(f"*CR{ctx.cr}*.fits"))
            if not candidates:
                raise FileNotFoundError(f"Official HSOS synoptic map not found: {official_map}")
            official_map = candidates[0]

        cmd = python_cmd(
            ctx.project_root / "hsos_pipeline" / "run_hsos_pipeline.py",
            "--map",
            official_map,
            "--work_dir",
            output_dir,
            "--cr",
            ctx.cr,
        )
        if args.skip_sphere:
            cmd.append("--skip_sphere")
        if args.skip_field_lines:
            cmd.append("--skip_field_lines")
        cmd.extend(_level1_args(args))
        cmd.extend(_pfss_args(args))
        ctx.run(source, "run", cmd, "hsos_pipeline.log")


def _run_full_disk_reconstruction(ctx: RunContext, args) -> None:
    source = "hsos"
    explicit_input_dir = Path(args.hsos_full_disk_dir) if getattr(args, "hsos_full_disk_dir", None) else None
    download_dir = explicit_input_dir or ctx.downloads_dir / "hsos_full_disk"
    output_dir = ctx.outputs_dir / source
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "download" in ctx.steps and explicit_input_dir is None:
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
            raise ValueError("HSOS full-disk reconstruction requires --hsos-hmi-reference or --hmi-map.")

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
        if not args.legacy_direct_products:
            cmd.append("--skip_vtk")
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
