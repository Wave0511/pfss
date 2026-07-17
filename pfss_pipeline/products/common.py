"""Shared validation and provenance helpers for Level 2-4 products."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pfsspy
import sunpy.map
from astropy.io import fits


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def software_versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "astropy", "sunpy", "pfsspy", "h5py", "pyvista", "streamtracer")
    result = {name: package_version(name) for name in packages}
    result["python"] = platform.python_version()
    result["platform"] = platform.platform()
    return result


def json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(json_value(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)
    return output


def infer_source(header: fits.Header, path: Path) -> str:
    source = str(header.get("SRCNAME", "")).strip().upper()
    if source:
        return source
    upper_name = path.name.upper()
    for candidate in ("HMI", "GONG", "HSOS"):
        if candidate in upper_name:
            return candidate
    raise ValueError(f"Cannot infer source from Level 1 FITS: {path}")


def infer_cr(header: fits.Header, path: Path) -> int:
    for key in ("CAR_ROT", "CARROT", "CARR_ROT", "CRNUM"):
        if header.get(key) is not None:
            return int(round(float(header[key])))
    import re

    match = re.search(r"CR(\d{4})", path.name, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot infer Carrington rotation from Level 1 FITS: {path}")


def load_level1_map(path: str | Path):
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    solar_map = sunpy.map.Map(str(input_path))
    data = np.asarray(solar_map.data, dtype=np.float64)
    header = fits.getheader(input_path, ext=0)
    if data.ndim != 2:
        raise ValueError(f"Level 1 input must be 2D, got {data.shape}: {input_path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Level 1 input contains non-finite values: {input_path}")
    if int(header.get("PRODLEV", -1)) != 1:
        raise ValueError(f"Expected PRODLEV=1 in {input_path}")
    if not bool(header.get("FLUXBAL", False)):
        raise ValueError(f"Expected a flux-balanced Level 1 map in {input_path}")

    # Input performs pfsspy's CEA/full-Sun checks. Level 1 rows already run
    # from south to north, matching the PFSS grid's increasing sin(latitude).
    pfsspy.Input(solar_map, 2, 2.5)
    source = infer_source(header, input_path)
    cr = infer_cr(header, input_path)
    return input_path, solar_map, header, source, cr


def find_valid_mask(level1_path: str | Path) -> Path | None:
    input_path = Path(level1_path)
    candidate = input_path.with_name(f"{input_path.stem}_valid_mask.fits")
    return candidate if candidate.is_file() else None


def load_valid_mask(level1_path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    mask_path = find_valid_mask(level1_path)
    if mask_path is None:
        return np.ones(shape, dtype=bool)
    mask = np.squeeze(np.asarray(fits.getdata(mask_path), dtype=np.uint8)).astype(bool)
    if mask.shape != shape:
        raise ValueError(f"Level 1 mask shape {mask.shape} does not match map shape {shape}: {mask_path}")
    return mask


def solve_pfss(solar_map, nrho: int, rss: float):
    if int(nrho) < 2:
        raise ValueError("nrho must be at least 2")
    if float(rss) <= 1.0:
        raise ValueError("rss must be greater than 1 solar radius")
    return pfsspy.pfss(pfsspy.Input(solar_map, int(nrho), float(rss)))


def product_stem(cr: int, source: str) -> str:
    return f"CR{int(cr):04d}_{source.upper()}"


def output_record(path: str | Path, root: str | Path) -> dict[str, Any]:
    output = Path(path)
    return {
        "path": str(output.resolve().relative_to(Path(root).resolve())).replace("\\", "/"),
        "size_bytes": output.stat().st_size,
        "sha256": sha256_file(output),
    }


def argv_string() -> str:
    return " ".join(sys.argv)
