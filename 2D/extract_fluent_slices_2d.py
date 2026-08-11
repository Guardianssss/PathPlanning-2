"""Extract validated fixed-altitude 2D slices from Fluent-derived 3D wind grids."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from planning_common_2d import AXIS_MAPPING, SLICE_FORMAT_VERSION, save_json


def fluent_array_to_grid(wind_model: np.ndarray) -> np.ndarray:
    """Convert ``(X,Y,Z,vx,vy,vz)`` to ``(X,Z,Y,vx,vz,vy)``."""
    wind_model = np.asarray(wind_model)
    if wind_model.ndim != 4 or wind_model.shape[-1] != 3:
        raise ValueError("Fluent wind array must have shape (X,Y,Z,3).")
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    return wind_grid[..., [0, 2, 1]]


def interpolate_height_slice(array: np.ndarray, altitude_m: float, lower_m: float, resolution_m: float):
    """Linearly interpolate the last spatial axis at a physical altitude."""
    if resolution_m <= 0:
        raise ValueError("resolution_m must be positive.")
    position = (float(altitude_m) - float(lower_m)) / float(resolution_m)
    if position < 0 or position > array.shape[2] - 1:
        raise ValueError(
            f"Altitude {altitude_m:g} m lies outside [{lower_m:g}, "
            f"{lower_m + resolution_m * (array.shape[2] - 1):g}] m."
        )
    low = int(np.floor(position))
    high = min(low + 1, array.shape[2] - 1)
    weight = position - low
    return (1.0 - weight) * array[:, :, low] + weight * array[:, :, high]


def _geometry_id(path: Path) -> str:
    return path.stem.split("__", 1)[0]


def _wind_speed(path: Path) -> float:
    match = re.search(r"__u(-?\d+(?:\.\d+)?)", path.stem)
    return float(match.group(1)) if match else float("nan")


def _find_metadata(source: Path, geometry_id: str, metadata_dirs: list[Path]) -> Path | None:
    candidates = [directory / f"{geometry_id}.json" for directory in metadata_dirs]
    # Batch geometries are stored in sibling directories such as
    # geometry/, geometry_sparse/, geometry_normal/, and geometry_dense/.
    # Search exact filenames only; never infer solid cells from wind NaNs.
    search_roots = (source.parent, *source.parents[:3])
    for root in search_roots:
        candidates.append(root / f"{geometry_id}.json")
        candidates.append(root / "geometry" / f"{geometry_id}.json")
        candidates.extend(
            directory / f"{geometry_id}.json"
            for directory in sorted(root.glob("geometry_*"))
            if directory.is_dir()
        )
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    return None


def obstacle_slice_from_buildings(
    buildings: list[dict],
    shape: tuple[int, int],
    altitude_m: float,
    x_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    resolution_m: float,
) -> np.ndarray:
    xs = x_bounds[0] + np.arange(shape[0]) * resolution_m
    zs = z_bounds[0] + np.arange(shape[1]) * resolution_m
    obstacle = np.zeros(shape, dtype=bool)
    for building in buildings:
        if altitude_m > float(building["height"]):
            continue
        obstacle |= (
            (np.abs(xs[:, None] - float(building["x"])) <= float(building["width"]) / 2.0)
            & (np.abs(zs[None, :] - float(building["z"])) <= float(building["depth"]) / 2.0)
        )
    return obstacle


def _load_source(path: Path) -> tuple[np.ndarray, np.ndarray | None, dict]:
    metadata: dict = {}
    occupancy = None
    if path.suffix.lower() == ".npy":
        wind_grid = fluent_array_to_grid(np.load(path))
    else:
        with np.load(path, allow_pickle=False) as data:
            if "wind_grid" in data:
                wind_grid = np.asarray(data["wind_grid"])
            elif "wind_3d" in data:
                wind_grid = np.asarray(data["wind_3d"])
            elif "wind" in data:
                wind_grid = fluent_array_to_grid(np.asarray(data["wind"]))
            elif "wind_model" in data:
                wind_grid = fluent_array_to_grid(np.asarray(data["wind_model"]))
            else:
                raise ValueError(
                    f"{path} contains no wind_grid, wind_3d, wind, or wind_model array."
                )
            if "occupancy_3d" in data:
                occupancy = np.asarray(data["occupancy_3d"], dtype=bool)
            elif "mask" in data:
                mask = np.asarray(data["mask"], dtype=bool)
                if "wind" in data or "wind_model" in data:
                    occupancy = mask.transpose(0, 2, 1)
                else:
                    occupancy = mask
            for name in ("geometry_id", "case_id", "wind_speed_mps", "resolution_m", "bounds"):
                if name in data:
                    metadata[name] = np.asarray(data[name]).copy()
            if all(name in data for name in ("xi", "yi", "zi")):
                xi, yi, zi = (np.asarray(data[name], dtype=float) for name in ("xi", "yi", "zi"))
                if len(xi) > 1:
                    metadata["resolution_m"] = np.asarray(float(xi[1] - xi[0]))
                resolution = float(np.asarray(metadata.get("resolution_m", 1.0)).reshape(-1)[0])
                metadata["horizontal_bounds"] = np.asarray(
                    ((xi[0], xi[-1] + resolution), (zi[0], zi[-1] + resolution)),
                    dtype=float,
                )
                metadata["height_lower_m"] = np.asarray(float(yi[0]))
    if wind_grid.ndim != 4 or wind_grid.shape[-1] != 3:
        raise ValueError(f"{path}: converted wind must have shape (W,H,D,3).")
    if occupancy is not None and occupancy.shape != wind_grid.shape[:3]:
        raise ValueError(f"{path}: occupancy_3d shape does not match wind_grid.")
    return wind_grid, occupancy, metadata


def extract_case(
    source: Path,
    altitudes: list[float],
    output: Path,
    metadata_dirs: list[Path],
    resolution_m: float,
    x_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    height_lower_m: float,
) -> list[Path]:
    wind_grid, occupancy_3d, embedded = _load_source(source)
    geometry_id = str(np.asarray(embedded.get("geometry_id", _geometry_id(source))).reshape(-1)[0])
    case_id = str(np.asarray(embedded.get("case_id", source.stem)).reshape(-1)[0])
    wind_speed = float(np.asarray(embedded.get("wind_speed_mps", _wind_speed(source))).reshape(-1)[0])
    if "resolution_m" in embedded:
        resolution_m = float(np.asarray(embedded["resolution_m"]).reshape(-1)[0])
    if "horizontal_bounds" in embedded:
        horizontal_bounds = np.asarray(embedded["horizontal_bounds"], dtype=float)
        x_bounds, z_bounds = tuple(horizontal_bounds[0]), tuple(horizontal_bounds[1])
    if "height_lower_m" in embedded:
        height_lower_m = float(np.asarray(embedded["height_lower_m"]).reshape(-1)[0])
    metadata_path = _find_metadata(source, geometry_id, metadata_dirs)
    buildings = None
    if metadata_path:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        buildings = payload.get("buildings", payload if isinstance(payload, list) else None)

    output.mkdir(parents=True, exist_ok=True)
    written = []
    for altitude in altitudes:
        raw_slice = interpolate_height_slice(wind_grid, altitude, height_lower_m, resolution_m)
        if occupancy_3d is not None:
            # Occupancy is categorical: a cell is blocked if either adjacent level is blocked.
            position = (altitude - height_lower_m) / resolution_m
            low, high = int(np.floor(position)), int(np.ceil(position))
            obstacle = occupancy_3d[:, :, low] | occupancy_3d[:, :, high]
        elif buildings is not None:
            obstacle = obstacle_slice_from_buildings(
                buildings, wind_grid.shape[:2], altitude, x_bounds, z_bounds, resolution_m
            )
        else:
            raise FileNotFoundError(
                f"No occupancy_3d or building metadata found for {source.name}; "
                "refusing to infer obstacles from NaNs."
            )
        finite = np.isfinite(raw_slice).all(axis=-1)
        unexpected = ~finite & ~obstacle
        if np.any(unexpected):
            raise ValueError(
                f"{source.name} at {altitude:g} m has {int(unexpected.sum())} "
                "non-finite cells outside the geometry obstacle mask."
            )
        valid = finite & ~obstacle
        clean = np.where(np.isfinite(raw_slice), raw_slice, 0.0)
        clean[obstacle] = 0.0
        destination = output / f"{case_id}__z{altitude:g}.npz"
        np.savez_compressed(
            destination,
            format_version=np.asarray(SLICE_FORMAT_VERSION),
            geometry_id=np.asarray(geometry_id),
            case_id=np.asarray(case_id),
            wind_speed_mps=np.asarray(wind_speed, dtype=np.float32),
            slice_altitude_m=np.asarray(altitude, dtype=np.float32),
            resolution_m=np.asarray(resolution_m, dtype=np.float32),
            bounds=np.asarray((x_bounds, z_bounds), dtype=np.float32),
            axis_mapping=np.asarray(json.dumps(AXIS_MAPPING, ensure_ascii=False)),
            obstacle_map=obstacle.astype(np.uint8),
            wind_x=clean[..., 0].astype(np.float32),
            wind_y=clean[..., 1].astype(np.float32),
            vertical_wind=clean[..., 2].astype(np.float32),
            valid_mask=valid.astype(np.uint8),
            source_file=np.asarray(str(source.resolve())),
        )
        written.append(destination)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--altitudes", nargs="+", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-dir", action="append", default=[])
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--x-bounds", nargs=2, type=float, default=(155.0, 255.0))
    parser.add_argument("--z-bounds", nargs=2, type=float, default=(155.0, 255.0))
    parser.add_argument("--height-lower", type=float, default=0.0)
    args = parser.parse_args()
    source = Path(args.input)
    if source.is_file():
        files = [source]
    else:
        candidates = sorted((*source.rglob("*.npy"), *source.rglob("*.npz")))
        # A sidecar NPZ contains the exact solid mask, so prefer it over a
        # same-stem NPY and avoid producing duplicate slices.
        by_stem = {}
        for path in candidates:
            key = (path.parent.resolve(), path.stem)
            if key not in by_stem or path.suffix.lower() == ".npz":
                by_stem[key] = path
        files = sorted(by_stem.values())
    if not files:
        raise FileNotFoundError(f"No .npy or .npz wind fields found under {source}.")
    metadata_dirs = [Path(path) for path in args.metadata_dir]
    output = Path(args.output)
    manifest = []
    for path in files:
        written = extract_case(
            path,
            args.altitudes,
            output,
            metadata_dirs,
            args.resolution,
            tuple(args.x_bounds),
            tuple(args.z_bounds),
            args.height_lower,
        )
        manifest.extend(str(path.resolve()) for path in written)
        print(f"{path.name}: wrote {len(written)} slice(s)")
    save_json(output / "manifest.json", {"format_version": SLICE_FORMAT_VERSION, "files": manifest})


if __name__ == "__main__":
    main()
