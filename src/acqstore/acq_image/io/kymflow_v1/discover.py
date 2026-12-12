"""Discover acquisition TIFF paths under a kymflow v1 folder."""

from __future__ import annotations

from pathlib import Path


def discover_rel_tif_paths(source_dir: Path) -> list[str]:
    """Return sorted relative ``*.tif`` paths under a v1 folder.

    Skips hidden path segments and the Declan helper tree ``cudmore_stalls``.

    Args:
        source_dir: Root of the kymflow v1 folder.

    Returns:
        Relative path strings using ``/`` separators.

    Raises:
        FileNotFoundError: If ``source_dir`` is not an existing directory.
    """
    if not source_dir.is_dir():
        raise FileNotFoundError(f"kymflow v1 source folder not found: {source_dir}")

    rel_paths: list[str] = []
    for path in sorted(source_dir.rglob("*.tif")):
        if any(part.startswith(".") for part in path.parts):
            continue
        if "cudmore_stalls" in path.parts:
            continue
        rel_paths.append(path.relative_to(source_dir).as_posix())
    return rel_paths


def source_tif_path(source_dir: Path, rel_tif: str) -> Path:
    """Return absolute source TIFF path.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute TIFF path.
    """
    return source_dir / rel_tif


def source_txt_path(source_dir: Path, rel_tif: str) -> Path:
    """Return absolute sibling Olympus ``*.txt`` path for a TIFF.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute ``*.txt`` path (may not exist).
    """
    return source_tif_path(source_dir, rel_tif).with_suffix(".txt")


def destination_tif_path(destination_dir: Path, rel_tif: str) -> Path:
    """Return absolute destination TIFF path preserving relative layout.

    Args:
        destination_dir: AcqStore save-as root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute destination TIFF path.
    """
    return destination_dir / rel_tif
