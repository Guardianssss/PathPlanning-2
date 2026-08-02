"""Generate reproducible urban CFD geometries and an auditable manifest.

The geometry coordinate system is X/Z horizontal and Y vertical.  Buildings
occupy a square region whose upstream edge is ``DomainConfig.upstream``.
Each output has a JSON sidecar; ``geometry_manifest.json`` is the batch index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DENSITY_PRESETS: dict[str, tuple[int, int]] = {
    # Calibrated for a 90 x 90 m region with 4--20 m footprints and 6 m gaps.
    # Larger ranges frequently cannot be packed and must not be silently truncated.
    "sparse": (8, 12),
    "normal": (13, 18),
    "dense": (19, 22),
}
HEIGHT_PROFILES = ("low", "mixed", "high")


@dataclass(frozen=True)
class DomainConfig:
    domain_x: float = 410.0
    domain_y: float = 240.0
    domain_z: float = 490.0
    upstream: float = 160.0

    def __post_init__(self) -> None:
        if min(self.domain_x, self.domain_y, self.domain_z) <= 0:
            raise ValueError("domain dimensions must be positive")
        if not 0 <= self.upstream < self.domain_z:
            raise ValueError("upstream must be in [0, domain_z)")


@dataclass(frozen=True)
class BuildingDistribution:
    density_class: str
    count_range: tuple[int, int]
    height_profile: str
    area_size: float = 90.0
    min_gap: float = 6.0

    def __post_init__(self) -> None:
        lo, hi = self.count_range
        if lo < 1 or lo > hi:
            raise ValueError("building count range must satisfy 1 <= min <= max")
        if self.area_size <= 0 or self.min_gap < 0:
            raise ValueError("area_size must be positive and min_gap non-negative")
        if self.height_profile not in HEIGHT_PROFILES:
            raise ValueError(f"unknown height profile: {self.height_profile}")


@dataclass(frozen=True)
class Building:
    x: float
    z: float
    width: float
    depth: float
    height: float


def _sample_height(rng: np.random.Generator, profile: str) -> float:
    ranges = {"low": (5, 31), "mixed": (5, 81), "high": (40, 81)}
    lo, hi = ranges[profile]
    return float(rng.integers(lo, hi))


def _candidate(rng: np.random.Generator, bounds: tuple[float, float, float, float],
               distribution: BuildingDistribution) -> Building:
    # Dense districts use narrower blocks, which permits more street canyons
    # without violating the same explicit clearance constraint.
    max_footprint = {"sparse": 20, "normal": 17, "dense": 13}[distribution.density_class]
    width = float(rng.integers(4, max_footprint + 1))
    depth = float(rng.integers(4, max_footprint + 1))
    x0, x1, z0, z1 = bounds
    x = float(rng.uniform(x0 + width / 2, x1 - width / 2))
    z = float(rng.uniform(z0 + depth / 2, z1 - depth / 2))
    return Building(x, z, width, depth, _sample_height(rng, distribution.height_profile))


def _gap(a: Building, b: Building) -> float:
    dx = max(0.0, abs(a.x - b.x) - (a.width + b.width) / 2)
    dz = max(0.0, abs(a.z - b.z) - (a.depth + b.depth) / 2)
    return math.hypot(dx, dz)


def generate_buildings(rng: np.random.Generator, distribution: BuildingDistribution,
                       domain: DomainConfig) -> list[Building]:
    """Generate exactly the requested count or fail instead of silently truncating."""
    target = int(rng.integers(distribution.count_range[0], distribution.count_range[1] + 1))
    cx = domain.domain_x / 2
    half = distribution.area_size / 2
    bounds = (cx - half, cx + half, domain.upstream, domain.upstream + distribution.area_size)
    if bounds[3] > domain.domain_z:
        raise ValueError("building region exceeds the CFD domain")

    buildings: list[Building] = []
    for _ in range(max(5000, target * 1000)):
        item = _candidate(rng, bounds, distribution)
        if all(_gap(item, other) >= distribution.min_gap for other in buildings):
            buildings.append(item)
            if len(buildings) == target:
                return buildings
    raise RuntimeError(
        f"could only place {len(buildings)}/{target} buildings; reduce count/min-gap "
        "or enlarge the building area"
    )


def geometry_metrics(buildings: list[Building], distribution: BuildingDistribution) -> dict[str, Any]:
    footprint = sum(b.width * b.depth for b in buildings)
    heights = np.asarray([b.height for b in buildings], dtype=float)
    gaps = [_gap(a, b) for i, a in enumerate(buildings) for b in buildings[i + 1:]]
    return {
        "building_count": len(buildings),
        "plan_area_fraction": footprint / distribution.area_size**2,
        "height_m": {"min": float(heights.min()), "mean": float(heights.mean()),
                     "max": float(heights.max()), "std": float(heights.std())},
        "minimum_pair_gap_m": min(gaps) if gaps else None,
    }


def create_dsco(buildings: list[Building], output_path: Path, domain: DomainConfig) -> None:
    try:
        from ansys.geometry.core import launch_modeler  # type: ignore[attr-defined]
        from ansys.geometry.core.math import Plane, Point2D, Point3D  # type: ignore[attr-defined]
        from ansys.geometry.core.sketch import Sketch  # type: ignore[attr-defined]
    except ImportError as exc:
        raise ImportError("install ansys-geometry-core to create .dsco files") from exc

    modeler = launch_modeler(transport_mode="insecure")  # type: ignore[arg-type]
    try:
        design = modeler.create_design("CFD_Domain")
        enclosure_component = design.add_component("EnclosureComp")
        building_component = design.add_component("BuildingsComp")
        xy = Plane(origin=Point3D([0, 0, 0]), direction_x=[1, 0, 0], direction_y=[0, 1, 0])
        sketch = Sketch(plane=xy)
        sketch.box(Point2D([domain.domain_x / 2, domain.domain_y / 2]),
                   domain.domain_x, domain.domain_y)
        enclosure = enclosure_component.extrude_sketch("EnclosureBody", sketch, domain.domain_z)
        if enclosure is None:
            raise RuntimeError("failed to extrude CFD enclosure")

        xz = Plane(origin=Point3D([0, 0, 0]), direction_x=[1, 0, 0], direction_y=[0, 0, 1])
        bodies = []
        for index, building in enumerate(buildings):
            sketch = Sketch(plane=xz)
            sketch.box(Point2D([building.x, building.z]), building.width, building.depth)
            body = building_component.extrude_sketch(f"Building_{index}", sketch, -building.height)
            if body is None:
                raise RuntimeError(f"failed to extrude Building_{index}")
            bodies.append(body)
        for body in bodies:
            enclosure.subtract(body)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _export_dsco(design, output_path)
    finally:
        modeler.close()


def _export_dsco(design: Any, output_path: Path) -> None:  # pragma: no cover
    result = design.export_to_disco()
    time.sleep(1)
    if result:
        source = Path(str(result))
        if source.is_dir():
            files = list(source.glob("*.dsco"))
            if files:
                shutil.move(str(files[0]), str(output_path))
            shutil.rmtree(source, ignore_errors=True)
        elif source.is_file() and source.resolve() != output_path.resolve():
            shutil.move(str(source), str(output_path))
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"DSCO export did not create a valid file: {output_path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cycle(values: Iterable[str], offset: int) -> str:
    items = tuple(values)
    return items[offset % len(items)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量生成分层城市 CFD 几何")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--density-classes", nargs="+", choices=sorted(DENSITY_PRESETS),
                        default=list(DENSITY_PRESETS))
    parser.add_argument("--height-profiles", nargs="+", choices=HEIGHT_PROFILES,
                        default=list(HEIGHT_PROFILES))
    parser.add_argument("--buildings", nargs=2, type=int,
                        help="覆盖密度预设的建筑数量范围（不建议用于正式数据集）")
    parser.add_argument("--area-size", type=float, default=90.0)
    parser.add_argument("--min-gap", type=float, default=6.0)
    parser.add_argument("--domain-x", type=float, default=410.0)
    parser.add_argument("--domain-y", type=float, default=240.0)
    parser.add_argument("--domain-z", type=float, default=490.0)
    parser.add_argument("--upstream", type=float, default=160.0)
    parser.add_argument("--output", default="3D/fluent_batch/geometry")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--metadata-only", action="store_true",
                        help="仅生成参数、QC 与清单，不启动 Geometry 服务")
    return parser.parse_args()


def main() -> int:  # pragma: no cover
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    domain = DomainConfig(args.domain_x, args.domain_y, args.domain_z, args.upstream)
    seed_sequence = np.random.SeedSequence(args.seed)
    child_seeds = seed_sequence.spawn(args.count)
    records: list[dict[str, Any]] = []

    for offset, child_seed in enumerate(child_seeds):
        index = args.start_index + offset
        density = _cycle(args.density_classes, offset)
        profile = _cycle(args.height_profiles, offset // len(args.density_classes))
        count_range = tuple(args.buildings) if args.buildings else DENSITY_PRESETS[density]
        distribution = BuildingDistribution(density, count_range, profile,
                                            args.area_size, args.min_gap)
        model_seed = int(child_seed.generate_state(1, dtype=np.uint64)[0])
        buildings = generate_buildings(np.random.default_rng(model_seed), distribution, domain)
        stem = f"building_{density}_{index:04d}"
        dsco_path = output_dir / f"{stem}.dsco"
        status = "metadata_only" if args.metadata_only else "complete"
        error = None
        try:
            if not args.metadata_only:
                create_dsco(buildings, dsco_path, domain)
        except Exception as exc:
            status, error = "failed", str(exc)

        record = {
            "schema_version": 2,
            "geometry_id": stem,
            "status": status,
            "error": error,
            "source_dsco": dsco_path.name,
            "sha256": _sha256(dsco_path) if dsco_path.exists() else None,
            "generation": {"master_seed": args.seed, "model_seed": model_seed,
                           "density_class": density, "height_profile": profile},
            "domain": asdict(domain),
            "distribution": asdict(distribution),
            "metrics": geometry_metrics(buildings, distribution),
            "coordinate_system": {"x": "horizontal_m", "y": "vertical_m", "z": "horizontal_m"},
            "boundary_naming_contract": {
                "supported_flow_direction": "z",
                "inlet": "inlet", "outlet": "outlet",
                "lateral_and_top_faces": "symmetry",
                "ground": "wall", "building_surfaces": "wall_buildings",
            },
            "buildings": [asdict(item) for item in buildings],
        }
        _write_json(output_dir / f"{stem}.json", record)
        records.append({key: record[key] for key in
                        ("geometry_id", "status", "error", "source_dsco", "sha256",
                         "generation", "metrics")})
        print(f"[{offset + 1}/{args.count}] {stem}: {status}, {len(buildings)} buildings, "
              f"density={density}, heights={profile}")

    manifest = {"schema_version": 2, "created_unix": time.time(),
                "master_seed": args.seed, "domain": asdict(domain), "geometries": records}
    _write_json(output_dir / "geometry_manifest.json", manifest)
    failures = sum(item["status"] == "failed" for item in records)
    print(f"manifest: {output_dir / 'geometry_manifest.json'}; failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
