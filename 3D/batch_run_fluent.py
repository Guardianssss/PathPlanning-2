"""Run a reproducible Fluent case matrix and write per-run QC records.

One JSON QC sidecar is produced for every selected mesh/reference-speed pair.
Supported mesh names are ``building_NNNN`` (legacy) and
``building_<sparse|normal|dense>_NNNN``.  All meshes use the fixed boundary
contract inlet/outlet/symmetry/wall/wall_buildings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


MESH_NAME = re.compile(
    r"^building_(?:(?P<family>sparse|normal|dense)_)?(?P<index>\d{4})$"
)
POWER_LAW_EXPONENTS = {"legacy": 0.22, "sparse": 0.18, "normal": 0.24, "dense": 0.32}
BOUNDARY_CONTRACT = {
    "velocity_inlet": ("inlet",),
    "pressure_outlet": ("outlet",),
    "symmetry": ("symmetry",),
    "wall": ("wall", "wall_buildings"),
}


@dataclass(frozen=True)
class MeshInput:
    path: Path
    stem: str
    family: str
    index: int


@dataclass(frozen=True)
class CFDCase:
    case_id: str
    mesh_path: str
    mesh_family: str
    mesh_index: int
    wind_speed_mps: float
    power_law_exponent: float


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mesh_stem(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".msh.h5") else path.stem


def discover_meshes(mesh_dir: Path, families: list[str], start_index: int | None,
                    end_index: int | None) -> tuple[list[MeshInput], dict[str, int]]:
    """Classify mesh names and prefer .msh.h5 when both formats exist."""
    by_stem: dict[str, Path] = {}
    ignored = 0
    for path in sorted((*mesh_dir.glob("*.msh"), *mesh_dir.glob("*.msh.h5"))):
        stem = _mesh_stem(path)
        if not MESH_NAME.fullmatch(stem):
            ignored += 1
            continue
        previous = by_stem.get(stem)
        if previous is None or path.name.endswith(".msh.h5"):
            by_stem[stem] = path

    inputs: list[MeshInput] = []
    inventory = {name: 0 for name in POWER_LAW_EXPONENTS}
    for stem, path in sorted(by_stem.items()):
        match = MESH_NAME.fullmatch(stem)
        assert match is not None
        mesh_family = match.group("family") or "legacy"
        index = int(match.group("index"))
        inventory[mesh_family] += 1
        if "all" not in families and mesh_family not in families:
            continue
        if start_index is not None and index < start_index:
            continue
        if end_index is not None and index > end_index:
            continue
        inputs.append(MeshInput(path.resolve(), stem, mesh_family, index))
    inventory["ignored"] = ignored
    return inputs, inventory


def build_case_matrix(meshes: list[MeshInput], speeds: list[float],
                      exponent_override: float | None) -> list[CFDCase]:
    if not speeds or any(not math.isfinite(speed) or speed <= 0 for speed in speeds):
        raise ValueError("wind speeds must be finite and positive")
    cases = []
    for mesh in meshes:
        exponent = (exponent_override if exponent_override is not None
                    else POWER_LAW_EXPONENTS[mesh.family])
        for speed in speeds:
            speed_tag = f"{speed:g}".replace(".", "p")
            case_id = f"{mesh.stem}__u{speed_tag}"
            cases.append(CFDCase(case_id, str(mesh.path), mesh.family, mesh.index,
                                 speed, exponent))
    return cases


def _state(obj: Any) -> Any:
    try:
        return obj.get_state()
    except Exception:
        try:
            return obj()
        except Exception:
            return None


def boundary_inventory(solver: Any) -> dict[str, list[str]]:
    state = _state(solver.settings.setup.boundary_conditions) or {}
    inventory: dict[str, list[str]] = {}
    if isinstance(state, dict):
        for kind, zones in state.items():
            if isinstance(zones, dict):
                inventory[str(kind).replace("-", "_")] = sorted(map(str, zones))
    return inventory


def _require_zone(inventory: dict[str, list[str]], zone: str, expected_type: str) -> None:
    available = inventory.get(expected_type, [])
    if zone not in available:
        raise RuntimeError(
            f"zone {zone!r} is not a {expected_type}; available {expected_type} zones: {available}. "
            f"All boundary types: {inventory}"
        )


def _set_value(setting: Any, value: Any) -> None:
    """Set a Fluent scalar/expression across PyFluent settings API variants."""
    try:
        setting.value = value
    except Exception:
        setting.set_state(value)


def power_law_expression(reference_speed: float, reference_height: float,
                         exponent: float, minimum_height: float) -> str:
    return (f"{reference_speed:.12g} [m/s] * "
            f"(max(Position.y, {minimum_height:.12g} [m]) / "
            f"{reference_height:.12g} [m])^{exponent:.12g}")


def validate_boundary_contract(inventory: dict[str, list[str]]) -> None:
    for boundary_type, zones in BOUNDARY_CONTRACT.items():
        for zone in zones:
            _require_zone(inventory, zone, boundary_type)


def setup_boundary_conditions(solver: Any, case: CFDCase, args: argparse.Namespace) -> dict[str, Any]:
    inventory = boundary_inventory(solver)
    validate_boundary_contract(inventory)
    bc = solver.settings.setup.boundary_conditions
    inlet = bc.velocity_inlet["inlet"]

    expression = power_law_expression(case.wind_speed_mps, args.reference_height,
                                      case.power_law_exponent, args.minimum_profile_height)
    expression_name = f"wind_profile_{case.case_id}".replace("-", "m").replace(".", "p")
    named_expressions = solver.settings.setup.named_expressions
    named_expressions[expression_name] = {
        "name": expression_name,
        "definition": expression,
        "description": "Atmospheric boundary-layer power-law inlet profile",
    }
    # The named inlet face is the physical upstream face. Normal-to-boundary
    # applies the height-dependent magnitude into the domain.
    inlet.momentum.velocity_specification_method = "Magnitude, Normal to Boundary"
    _set_value(inlet.momentum.velocity_magnitude, expression_name)
    inlet.turbulence.turbulence_specification = "Intensity and Viscosity Ratio"
    inlet.turbulence.turbulent_intensity = args.turbulence_intensity
    inlet.turbulence.turbulent_viscosity_ratio = args.viscosity_ratio
    bc.pressure_outlet["outlet"].momentum.gauge_pressure = 0.0
    sample_heights = [args.minimum_profile_height, args.reference_height, args.domain_height]
    sample_speeds = [case.wind_speed_mps *
                     (max(height, args.minimum_profile_height) / args.reference_height) **
                     case.power_law_exponent for height in sample_heights]
    return {
        "inventory": inventory,
        "boundary_contract": BOUNDARY_CONTRACT,
        "inlet": "inlet", "outlet": "outlet",
        "symmetry": "symmetry", "walls": ["wall", "wall_buildings"],
        "profile_model": "power_law", "named_expression": expression_name,
        "expression": expression, "flow_direction": "inlet_to_outlet_normal",
        "reference_speed_mps": case.wind_speed_mps,
        "reference_height_m": args.reference_height,
        "power_law_exponent": case.power_law_exponent,
        "minimum_profile_height_m": args.minimum_profile_height,
        "sample_profile": [{"height_m": height, "speed_mps": speed}
                           for height, speed in zip(sample_heights, sample_speeds)],
        "gauge_pressure_pa": 0.0,
        "turbulence_intensity": args.turbulence_intensity,
        "turbulent_viscosity_ratio": args.viscosity_ratio,
    }


def collect_mesh_statistics(solver: Any) -> dict[str, Any]:
    """Best-effort API collection. Missing values remain null, never fabricated."""
    result = {"cell_count": None, "face_count": None, "node_count": None,
              "minimum_orthogonal_quality": None, "maximum_aspect_ratio": None,
              "local_size_m": None}
    # ``solver.fields.field_info`` was removed because PyFluent deprecated it
    # in 0.34.  Settings data is best-effort; unavailable values stay null.
    candidates = (getattr(getattr(solver, "settings", None), "mesh", None),)
    for candidate in candidates:
        state = _state(candidate)
        if not isinstance(state, dict):
            continue
        flat = json.dumps(state, default=str)
        for key, patterns in {
            "cell_count": (r'"(?:cell_count|cells)"\s*:\s*(\d+)',),
            "face_count": (r'"(?:face_count|faces)"\s*:\s*(\d+)',),
            "node_count": (r'"(?:node_count|nodes)"\s*:\s*(\d+)',),
        }.items():
            match = next((re.search(pattern, flat) for pattern in patterns
                          if re.search(pattern, flat)), None)
            if match:
                result[key] = int(match.group(1))
    return result


def residual_snapshot(solver: Any) -> dict[str, Any]:
    try:
        state = _state(solver.settings.solution.monitor.residual)  # PyFluent 0.40
    except Exception:
        state = None
    return {"raw_state": state, "available": state is not None}


def parse_residual_transcript(path: Path, threshold: float) -> dict[str, Any]:
    """Extract the six Fluent residual columns and evaluate convergence."""
    names = ("continuity", "x_velocity", "y_velocity", "z_velocity", "k", "epsilon")
    result: dict[str, Any] = {
        "transcript": str(path), "curve": [], "available": False,
        "threshold": threshold, "converged": False, "final": None,
    }
    if not path.exists():
        return result
    number = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = number.findall(line)
        # Solver rows contain iteration + six residuals.  Ignore hybrid
        # initialization rows (iteration + scalar-0) and elapsed-time fields.
        if len(fields) < 7 or not fields[0].isdigit():
            continue
        values = [float(value) for value in fields[:7]]
        if all(math.isfinite(value) for value in values):
            result["curve"].append({
                "iteration": int(values[0]),
                "residuals": dict(zip(names, values[1:])),
            })
    result["available"] = bool(result["curve"])
    result["row_count"] = len(result["curve"])
    if result["curve"]:
        result["final"] = result["curve"][-1]
        result["converged"] = all(
            value <= threshold for value in result["final"]["residuals"].values()
        )
    return result


def mass_balance(solver: Any, inlet: str, outlet: str) -> dict[str, Any]:
    """Use a Fluent report definition when supported by the installed version."""
    result = {"inlet_kg_s": None, "outlet_kg_s": None, "imbalance_kg_s": None,
              "relative_error": None, "available": False}
    try:
        report_definitions = solver.settings.solution.report_definitions
        reports = report_definitions.flux
        values = {}
        for label, zone in (("inlet", inlet), ("outlet", outlet)):
            name = f"qc_mass_{label}"
            try:
                reports.create(name=name)
            except Exception:
                pass
            report = reports[name]
            report.report_type = "flux-massflow"
            report.boundaries = [zone]
            computed = report_definitions.compute(report_defs=[name])
            numeric = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?",
                                 str(computed))
            if not numeric:
                raise RuntimeError(f"mass-flow report returned no numeric value: {computed!r}")
            values[label] = float(numeric[-1])
        imbalance = values["inlet"] + values["outlet"]
        scale = max(abs(values["inlet"]), abs(values["outlet"]), 1e-12)
        result.update({"inlet_kg_s": values["inlet"], "outlet_kg_s": values["outlet"],
                       "imbalance_kg_s": imbalance,
                       "relative_error": abs(imbalance) / scale, "available": True})
    except Exception as exc:
        result["error"] = str(exc)
    return result


def export_velocity_csv(solver: Any, output_csv: Path, surface: str | None) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_csv.unlink(missing_ok=True)
    surfaces = [surface] if surface else []
    try:
        solver.settings.file.export.ascii(
            file_name=output_csv.as_posix(), surface_name_list=surfaces,
            # Fluent ASCII already writes node/cell coordinates.  Requesting
            # coordinates again duplicates the three columns.
            quantities=["x-velocity", "y-velocity", "z-velocity"],
        )
    except Exception as first_error:
        path = output_csv.as_posix().replace('"', '')
        command = (f'(ti-menu-load-string "/file/export/ascii \\"{path}\\" () yes yes '
                   'x-velocity y-velocity z-velocity q")')
        try:
            solver.scheme.eval(command)
        except Exception as second_error:
            raise RuntimeError(f"ASCII export failed: {first_error}; fallback: {second_error}")
    if not output_csv.is_file() or output_csv.stat().st_size == 0:
        raise RuntimeError("Fluent returned from export without creating a non-empty file")


def validate_export(path: Path) -> dict[str, Any]:
    result = {"exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else 0,
              "row_count": 0, "finite_fraction": None, "columns": [], "delimiter": None}
    if not path.is_file():
        return result
    required = ("x-coordinate", "y-coordinate", "z-coordinate",
                "x-velocity", "y-velocity", "z-velocity")
    finite = total = rows = 0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        header_line = stream.readline().strip()
        comma_delimited = "," in header_line
        def split(line: str) -> list[str]:
            return ([item.strip() for item in line.split(",")]
                    if comma_delimited else line.split())

        columns = [item.strip().lower() for item in split(header_line)]
        result.update({"columns": columns,
                       "delimiter": "comma" if comma_delimited else "whitespace"})
        missing = [name for name in required if name not in columns]
        if missing:
            result["error"] = f"missing required columns: {missing}"
            return result
        indices = [columns.index(name) for name in required]
        for line in stream:
            fields = split(line.strip())
            if len(fields) <= max(indices):
                continue
            try:
                values = [float(fields[index].strip(" ()")) for index in indices]
            except ValueError:
                continue
            rows += 1
            finite += sum(math.isfinite(value) for value in values)
            total += len(values)
    result.update({"row_count": rows, "finite_fraction": finite / total if total else 0.0})
    return result


def run_case(case: CFDCase, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    import ansys.fluent.core as pyfluent

    started = time.time()
    csv_path = output_dir / f"{case.case_id}.csv"
    qc_path = output_dir / "qc" / f"{case.case_id}.json"
    qc: dict[str, Any] = {
        "schema_version": 3, "case": asdict(case), "status": "running",
        "started_unix": started, "mesh_sha256": _sha256(Path(case.mesh_path)),
        "software": {"python": sys.version, "platform": platform.platform(),
                     "pyfluent": getattr(pyfluent, "__version__", "unknown"),
                     "fluent_product_version": args.product_version},
        "solver": {"viscous_model": args.viscous_model, "iterations": args.iterations,
                   "processor_count": args.processors},
    }
    _json(qc_path, qc)
    solver = None
    try:
        solver = pyfluent.launch_fluent(
            product_version=args.product_version, mode=pyfluent.FluentMode.SOLVER,
            processor_count=args.processors, cleanup_on_exit=True, start_timeout=args.start_timeout)
        solver.settings.file.read(file_name=case.mesh_path, file_type="case")
        qc["mesh"] = collect_mesh_statistics(solver)
        qc["mesh"].update({"study_level": args.mesh_level,
                           "nominal_local_size_m": args.nominal_local_size})
        solver.settings.setup.models.viscous.model = args.viscous_model
        qc["boundary_conditions"] = setup_boundary_conditions(solver, case, args)
        qc["residuals_before"] = residual_snapshot(solver)
        transcript_path = output_dir / "transcripts" / f"{case.case_id}.log"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_error = None
        try:
            solver.transcript.start(file_name=transcript_path.as_posix())
        except Exception as exc:
            transcript_error = str(exc)
        solver.settings.solution.initialization.hybrid_initialize()
        solver.settings.solution.run_calculation.iterate(iter_count=args.iterations)
        qc["residuals_after"] = residual_snapshot(solver)
        try:
            solver.transcript.stop()
        except Exception as exc:
            transcript_error = transcript_error or str(exc)
        qc["residual_history"] = parse_residual_transcript(
            transcript_path, args.residual_threshold
        )
        if transcript_error:
            qc["residual_history"]["transcript_error"] = transcript_error
        qc["mass_balance"] = mass_balance(solver, "inlet", "outlet")
        export_velocity_csv(solver, csv_path, args.surface)
        qc["export"] = validate_export(csv_path)
        archive = output_dir / "case_data" / f"{case.case_id}.cas.h5"
        archive.parent.mkdir(parents=True, exist_ok=True)
        solver.settings.file.write(file_name=archive.as_posix(), file_type="case-data")

        residual_data_present = qc["residual_history"].get("available", False)
        residual_converged = qc["residual_history"].get("converged", False)
        convergence_ok = residual_converged or args.allow_unconverged
        required = [qc["export"]["row_count"] > 0,
                    qc["export"]["finite_fraction"] == 1.0,
                    qc["mass_balance"].get("available", False),
                    residual_data_present,
                    convergence_ok]
        mass_ok = (qc["mass_balance"].get("relative_error") is not None and
                   qc["mass_balance"]["relative_error"] <= args.max_mass_imbalance)
        qc["quality_control"] = {
            "mass_balance_pass": mass_ok,
            "residual_data_present": residual_data_present,
            "residual_converged": residual_converged,
            "convergence_required": not args.allow_unconverged,
            "convergence_pass": convergence_ok,
            "export_pass": all(required[:2]),
            "complete": all(required),
            "pass": all(required) and mass_ok,
            "thresholds": {
                "max_relative_mass_imbalance": args.max_mass_imbalance,
                "max_scaled_residual": args.residual_threshold,
            },
        }
        qc["status"] = "passed" if qc["quality_control"]["pass"] else "qc_failed"
    except Exception as exc:
        qc.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if solver is not None:
            try:
                solver.exit()
            except Exception as exc:
                qc["solver_exit_error"] = str(exc)
        qc["elapsed_seconds"] = time.time() - started
        _json(qc_path, qc)
    return qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量运行 Fluent CFD 工况矩阵并执行 QC")
    parser.add_argument("--mesh-dir", default="3D/fluent_batch/meshed")
    parser.add_argument(
        "--mesh-family", nargs="+",
        choices=["all", "legacy", "sparse", "normal", "dense"], default=["all"],
        help="选择一个或多个建筑环境，例如 --mesh-family sparse normal dense",
    )
    parser.add_argument("--start-index", type=int, help="仅计算编号不小于该值的网格")
    parser.add_argument("--end-index", type=int, help="仅计算编号不大于该值的网格")
    parser.add_argument("--output-dir", default="3D/fluent_batch/results")
    parser.add_argument("--wind-speeds", nargs="+", type=float, default=[2.0, 5.0, 8.0])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--processors", type=int, default=6)
    parser.add_argument("--product-version", default="26.1")
    parser.add_argument("--start-timeout", type=int, default=180)
    parser.add_argument("--viscous-model", default="k-epsilon")
    parser.add_argument("--turbulence-intensity", type=float, default=0.05)
    parser.add_argument("--viscosity-ratio", type=float, default=10.0)
    parser.add_argument("--reference-height", type=float, default=10.0,
                        help="--wind-speeds 所对应的参考高度 (m)")
    parser.add_argument("--power-law-exponent", type=float,
                        help="覆盖密度默认值：legacy=.22, sparse=.18, normal=.24, dense=.32")
    parser.add_argument("--minimum-profile-height", type=float, default=0.5,
                        help="近地面风廓线截断高度 (m)")
    parser.add_argument("--domain-height", type=float, default=240.0,
                        help="计算域最高 Y 坐标，仅用于 QC 风速采样")
    parser.add_argument("--max-mass-imbalance", type=float, default=0.01)
    parser.add_argument("--residual-threshold", type=float, default=1e-3,
                        help="六个缩放残差均需不高于该值")
    parser.add_argument("--allow-unconverged", action="store_true",
                        help="仅用于冒烟测试：允许未收敛工况通过收敛项 QC")
    parser.add_argument("--mesh-level", choices=["coarse", "medium", "fine", "production"],
                        default="production")
    parser.add_argument("--nominal-local-size", type=float,
                        help="建筑附近名义网格尺寸 (m)，写入 QC 供网格无关性审计")
    parser.add_argument("--surface")
    parser.add_argument("--plan-only", action="store_true",
                        help="只生成 case_manifest.json，不启动 Fluent")
    parser.add_argument("--skip-existing-passed", action="store_true")
    return parser.parse_args()


def main() -> int:  # pragma: no cover
    args = parse_args()
    if args.reference_height <= 0 or args.minimum_profile_height <= 0:
        raise ValueError("profile heights must be positive")
    if args.domain_height < args.minimum_profile_height:
        raise ValueError("domain height must exceed minimum profile height")
    if args.power_law_exponent is not None and not 0 <= args.power_law_exponent <= 1:
        raise ValueError("power-law exponent must be in [0, 1]")
    if args.residual_threshold <= 0:
        raise ValueError("--residual-threshold must be positive")
    if (args.start_index is not None and args.end_index is not None and
            args.start_index > args.end_index):
        raise ValueError("--start-index must not exceed --end-index")
    selected_families = list(dict.fromkeys(args.mesh_family))
    if "all" in selected_families and len(selected_families) > 1:
        raise ValueError("--mesh-family 中 all 不能与其他类别同时使用")
    meshes, inventory = discover_meshes(Path(args.mesh_dir), selected_families,
                                        args.start_index, args.end_index)
    if not meshes:
        raise FileNotFoundError(
            f"no meshes for {selected_families!r} in {args.mesh_dir}; inventory={inventory}"
        )
    cases = build_case_matrix(meshes, args.wind_speeds, args.power_law_exponent)
    output_dir = Path(args.output_dir)
    selection_tag = "_".join(selected_families)
    manifest_path = output_dir / f"case_manifest_{selection_tag}.json"
    manifest: dict[str, Any] = {
        "schema_version": 3, "created_unix": time.time(),
        "boundary_contract": BOUNDARY_CONTRACT, "mesh_inventory": inventory,
        "configuration": {**vars(args), "mesh_family": selected_families},
        "cases": [asdict(case) for case in cases],
    }
    _json(manifest_path, manifest)
    print(f"mesh inventory: {inventory}")
    print(f"selected families: {selected_families}")
    print(f"selected {len(meshes)} mesh(es) x {len(args.wind_speeds)} speed(s) "
          f"= {len(cases)} case(s)")
    print(f"manifest: {manifest_path}")
    if args.plan_only:
        return 0

    summaries = []
    for index, case in enumerate(cases, 1):
        qc_path = output_dir / "qc" / f"{case.case_id}.json"
        if args.skip_existing_passed and qc_path.exists():
            old = json.loads(qc_path.read_text(encoding="utf-8"))
            if old.get("status") == "passed":
                summaries.append({"case_id": case.case_id, "status": "skipped_passed"})
                continue
        print(f"[{index}/{len(cases)}] {case.case_id}")
        qc = run_case(case, output_dir, args)
        if qc["status"] == "passed":
            print("  [PASS] export, mass balance and convergence checks passed")
        elif qc["status"] == "failed":
            print(f"  [FAILED] {qc.get('error', 'unknown runtime error')}")
        else:
            quality = qc.get("quality_control", {})
            failed_checks = [name for name in
                             ("export_pass", "mass_balance_pass", "convergence_pass")
                             if not quality.get(name, False)]
            print(f"  [QC_FAILED] {', '.join(failed_checks)}")
        summaries.append({"case_id": case.case_id, "status": qc["status"],
                          "elapsed_seconds": qc.get("elapsed_seconds")})
    manifest["results"] = summaries
    _json(manifest_path, manifest)
    failures = sum(item["status"] not in {"passed", "skipped_passed"} for item in summaries)
    print(f"finished: {len(summaries) - failures} accepted, {failures} failed/QC-failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
