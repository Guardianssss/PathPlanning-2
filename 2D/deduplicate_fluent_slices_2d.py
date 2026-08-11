"""Find and optionally delete altitude slices with duplicate obstacle maps.

The default mode is a read-only dry run.  Files are compared only inside the
same ``case_id`` so different wind-speed cases are never collapsed together.
Use ``--apply`` to delete duplicates and update ``manifest.json`` atomically.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class SliceRecord:
    path: Path
    geometry_id: str
    case_id: str
    altitude_m: float
    obstacle_signature: str
    obstacle_cells: int


def _scalar(data, name: str, default):
    if name not in data:
        return default
    value = np.asarray(data[name])
    if value.size == 0:
        return default
    item = value.reshape(-1)[0]
    return item.item() if hasattr(item, "item") else item


def _filename_case_id(path: Path) -> str:
    return re.sub(r"__z-?\d+(?:\.\d+)?$", "", path.stem)


def _filename_altitude(path: Path) -> float:
    match = re.search(r"__z(-?\d+(?:\.\d+)?)$", path.stem)
    if not match:
        raise ValueError("missing slice_altitude_m and filename has no '__z<height>' suffix")
    return float(match.group(1))


def obstacle_signature(obstacle_map: np.ndarray) -> str:
    obstacle = np.asarray(obstacle_map, dtype=bool)
    digest = hashlib.sha256()
    digest.update(np.asarray(obstacle.shape, dtype=np.int64).tobytes())
    digest.update(np.packbits(obstacle.reshape(-1)).tobytes())
    return digest.hexdigest()


def read_slice_record(path: Path) -> SliceRecord:
    with np.load(path, allow_pickle=False) as data:
        if "obstacle_map" not in data:
            raise ValueError("missing obstacle_map")
        obstacle = np.asarray(data["obstacle_map"], dtype=bool)
        if obstacle.ndim != 2:
            raise ValueError(f"obstacle_map must be 2D, got shape {obstacle.shape}")
        case_id = str(_scalar(data, "case_id", _filename_case_id(path)))
        geometry_id = str(_scalar(data, "geometry_id", case_id.split("__u", 1)[0]))
        altitude = float(_scalar(data, "slice_altitude_m", _filename_altitude(path)))
    return SliceRecord(
        path=path.resolve(),
        geometry_id=geometry_id,
        case_id=case_id,
        altitude_m=altitude,
        obstacle_signature=obstacle_signature(obstacle),
        obstacle_cells=int(obstacle.sum()),
    )


def find_duplicates(records: list[SliceRecord], keep: str = "lowest") -> list[dict]:
    if keep not in {"lowest", "highest"}:
        raise ValueError("keep must be 'lowest' or 'highest'.")
    grouped: dict[tuple[str, str], list[SliceRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.case_id, record.obstacle_signature)].append(record)

    duplicates = []
    reverse = keep == "highest"
    for (case_id, signature), candidates in sorted(grouped.items()):
        ordered = sorted(candidates, key=lambda item: (item.altitude_m, str(item.path)), reverse=reverse)
        retained = ordered[0]
        for redundant in ordered[1:]:
            duplicates.append({
                "geometry_id": redundant.geometry_id,
                "case_id": case_id,
                "obstacle_signature": signature,
                "obstacle_cells": redundant.obstacle_cells,
                "kept_file": str(retained.path),
                "kept_altitude_m": retained.altitude_m,
                "removed_file": str(redundant.path),
                "removed_altitude_m": redundant.altitude_m,
            })
    return sorted(
        duplicates,
        key=lambda item: (item["case_id"], item["removed_altitude_m"], item["removed_file"]),
    )


def _assert_within_root(path: Path, root: Path) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Refusing to delete path outside input root: {path}") from exc


def update_manifest(manifest_path: Path, removed_paths: set[Path]) -> bool:
    if not manifest_path.is_file():
        return False
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = payload.get("files")
    if not isinstance(files, list):
        raise ValueError(f"{manifest_path} does not contain a list-valued 'files' field.")
    payload["files"] = [
        value for value in files
        if Path(value).resolve() not in removed_paths
    ]
    payload["deduplication"] = {
        "removed_count": len(removed_paths),
        "comparison": "exact obstacle_map equality within case_id",
    }
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(manifest_path)
    return True


def apply_deletions(root: Path, duplicates: list[dict], manifest_name: str) -> tuple[int, bool]:
    targets = {Path(item["removed_file"]).resolve() for item in duplicates}
    for target in targets:
        _assert_within_root(target, root)
        if not target.is_file():
            raise FileNotFoundError(f"Deletion target disappeared before apply: {target}")
    for target in sorted(targets):
        target.unlink()
    manifest_updated = update_manifest(root / manifest_name, targets)
    return len(targets), manifest_updated


def build_report(
    root: Path,
    records: list[SliceRecord],
    duplicates: list[dict],
    errors: list[dict],
    keep: str,
    applied: bool,
    manifest_updated: bool,
) -> dict:
    duplicate_cases = sorted({item["case_id"] for item in duplicates})
    return {
        "input": str(root.resolve()),
        "mode": "apply" if applied else "dry_run",
        "comparison": "exact obstacle_map equality within case_id",
        "keep_policy": keep,
        "scanned_files": len(records) + len(errors),
        "valid_files": len(records),
        "case_count": len({record.case_id for record in records}),
        "duplicate_case_count": len(duplicate_cases),
        "duplicate_file_count": len(duplicates),
        "remaining_file_count": len(records) - (len(duplicates) if applied else 0),
        "manifest_updated": manifest_updated,
        "errors": errors,
        "duplicates": duplicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Slice dataset directory.")
    parser.add_argument(
        "--keep",
        choices=("lowest", "highest"),
        default="lowest",
        help="Altitude retained for each identical obstacle distribution.",
    )
    parser.add_argument("--apply", action="store_true", help="Actually delete duplicate files.")
    parser.add_argument(
        "--ignore-errors",
        action="store_true",
        help="Continue with valid files if malformed NPZ files are found.",
    )
    parser.add_argument("--manifest-name", default="manifest.json")
    parser.add_argument("--report", help="JSON report path; defaults inside input when --apply is used.")
    args = parser.parse_args()

    root = Path(args.input).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = sorted(root.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No NPZ slices found below {root}.")
    records, errors = [], []
    for path in paths:
        try:
            records.append(read_slice_record(path))
        except Exception as exc:
            errors.append({"file": str(path.resolve()), "error": str(exc)})
    if errors and not args.ignore_errors:
        sample = "\n".join(f"  {item['file']}: {item['error']}" for item in errors[:10])
        raise RuntimeError(
            f"Found {len(errors)} malformed slice file(s); no deletion performed.\n{sample}\n"
            "Use --ignore-errors only after reviewing these files."
        )

    duplicates = find_duplicates(records, keep=args.keep)
    manifest_updated = False
    deleted_count = 0
    if args.apply and duplicates:
        deleted_count, manifest_updated = apply_deletions(root, duplicates, args.manifest_name)
    report = build_report(
        root, records, duplicates, errors, args.keep, args.apply, manifest_updated
    )
    report_path = Path(args.report).resolve() if args.report else (
        root / "deduplication_report.json" if args.apply else None
    )
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Scanned {len(records)} valid slices in {report['case_count']} cases; "
        f"found {len(duplicates)} duplicate altitude slices across "
        f"{report['duplicate_case_count']} cases."
    )
    if args.apply:
        print(f"Deleted {deleted_count} files; manifest_updated={manifest_updated}.")
    else:
        print("Dry run only: no files were deleted. Re-run with --apply after reviewing the result.")
    if report_path:
        print(f"Report: {report_path}")
    for item in duplicates[:20]:
        print(
            f"  DELETE z={item['removed_altitude_m']:g}: {Path(item['removed_file']).name} "
            f"(same obstacles as z={item['kept_altitude_m']:g})"
        )
    if len(duplicates) > 20:
        print(f"  ... {len(duplicates) - 20} additional duplicates omitted from console output")


if __name__ == "__main__":
    main()


__all__ = [
    "SliceRecord",
    "obstacle_signature",
    "read_slice_record",
    "find_duplicates",
    "apply_deletions",
    "update_manifest",
]
