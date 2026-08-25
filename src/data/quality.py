"""Reusable data-quality checks, producing machine-readable (JSON) reports.

Covers the checks enumerated in project spec section 4 that are generic across modalities:
corrupted files, exact duplicates (via content hash), and missing/invalid required fields. Each
check function returns a plain dict so it can be assembled into a single report and serialized
without any custom encoder logic.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def check_image_file(path: Path) -> dict:
    """Attempt to open and fully load an image; report corruption if it fails."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = img.convert("RGB")
            width, height = img.size
        return {"path": str(path), "corrupted": False, "width": width, "height": height}
    except (UnidentifiedImageError, OSError, ValueError) as e:
        return {"path": str(path), "corrupted": True, "error": str(e)}


def file_content_hash(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def find_exact_duplicates(paths: list[Path]) -> dict[str, list[str]]:
    """Group files by content hash; return only groups with >1 member (i.e. actual duplicates)."""
    by_hash: dict[str, list[str]] = {}
    for p in paths:
        h = file_content_hash(p)
        by_hash.setdefault(h, []).append(str(p))
    return {h: members for h, members in by_hash.items() if len(members) > 1}


def check_text_post(text: str, min_length: int = 3) -> dict:
    issues = []
    stripped = text.strip() if text else ""
    if not stripped:
        issues.append("empty")
    elif len(stripped) < min_length:
        issues.append("too_short")
    return {"valid": len(issues) == 0, "issues": issues, "length": len(stripped)}


def check_coordinates(lat: float | None, lon: float | None) -> dict:
    issues = []
    if lat is None or lon is None:
        issues.append("missing")
    else:
        if not (-90 <= lat <= 90):
            issues.append("invalid_latitude")
        if not (-180 <= lon <= 180):
            issues.append("invalid_longitude")
        if lat == 0 and lon == 0:
            issues.append("null_island")  # classic sentinel-value bug indicator
    return {"valid": len(issues) == 0, "issues": issues}
