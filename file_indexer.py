from __future__ import annotations

from pathlib import Path
import re

import xarray as xr


VALID_EXTENSIONS = {".tif", ".tiff"}


FILENAME_PATTERN = re.compile(
    r"^MTRL-(?P<material_number>[^_]+)"
    r"_FA-(?P<fa_number>[^_]+)"
    r"_(?P<mask_number>[^_]+)"
    r"_(?P<lot_id>\d{5})"
    r"_(?P<wafer_id>\d{4})"
    r"_(?P<row>\d+)-(?P<column>\d+)-(?P<slot>\d+)$"
)


def parse_file_metadata(file_path: str | Path) -> dict[str, str | int | None]:
    """Parse metadata from a filename like MTRL-123_FA-456_B123_98764_1234_4-1-2."""
    path = Path(file_path)
    match = FILENAME_PATTERN.match(path.stem)

    metadata: dict[str, str | int | None] = {
        "material_number": None,
        "fa_number": None,
        "mask_number": None,
        "lot_id": None,
        "wafer_id": None,
        "row": None,
        "column": None,
        "slot": None,
    }

    if not match:
        return metadata

    groups = match.groupdict()
    metadata.update(
        {
            "material_number": groups["material_number"],
            "fa_number": groups["fa_number"],
            "mask_number": groups["mask_number"],
            "lot_id": groups["lot_id"],
            "wafer_id": groups["wafer_id"],
            "row": int(groups["row"]),
            "column": int(groups["column"]),
            "slot": int(groups["slot"]),
        }
    )
    return metadata


def build_file_index(root_path: str | Path) -> xr.Dataset:
    """Return an xarray dataset with one row per file under root_path."""
    root = Path(root_path).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )
    metadata = [parse_file_metadata(path) for path in files]

    return xr.Dataset(
        data_vars={
            "file_name": ("file", [path.name for path in files]),
            "file_path": ("file", [str(path) for path in files]),
            "material_number": ("file", [item["material_number"] for item in metadata]),
            "fa_number": ("file", [item["fa_number"] for item in metadata]),
            "mask_number": ("file", [item["mask_number"] for item in metadata]),
            "lot_id": ("file", [item["lot_id"] for item in metadata]),
            "wafer_id": ("file", [item["wafer_id"] for item in metadata]),
            "row": ("file", [item["row"] for item in metadata]),
            "column": ("file", [item["column"] for item in metadata]),
            "slot": ("file", [item["slot"] for item in metadata]),
        },
        coords={
            "file": list(range(len(files))),
        },
        attrs={
            "root_path": str(root),
            "file_count": len(files),
        },
    )


if __name__ == "__main__":
    index = build_file_index(r"C:\path\to\your\folder")
    print(index)
