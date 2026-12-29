"""A small interface for generating and comparing designs in one fixed frame."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .acceleration import ExecutionRecord, SolverSettings, effective, record as record_execution, for_problem, validate
from .core.optimizer import _resolve_backend, top3d
from .core.feasibility import preflight
from .core.physical import _physical_density, unproject
from .core.quality import assess_design, verification_summary
from .problem import Problem
from .utils.export import cell_surface, voxel_to_stl
from .utils.release_notice import warn_once
from .utils.stl_sampling import sample_stl


@dataclass(frozen=True)
class OptimizationSettings:
    """Set rmin=R/domain.pitch for world radius R. Acceleration defaults to auto.

    By default neither device assembles the stiffness matrix. matrix_free=False
    selects a direct solver on the CPU and assembled CUDA for OC. MMA uses
    matrix-free CUDA and accepts cuda_devices for independent load cases.
    Set acceleration to "cpu", "cuda" or "metal" to require that backend.
    Use SolverSettings to pin a method. The legacy use_gpu flag keeps the
    original algorithm and explicit CUDA flags. Result.execution.to_settings()
    reproduces the selected policy without choosing the device again.
    """

    rmin: float = 1.5
    penal: float = 3.0
    maxloop: int = 2000
    tolx: float = 0.01
    projection: bool = False
    projection_beta: float = 16.0
    beta_continuation: bool = True
    penal_continuation: bool = False
    continuation_interval: int = 50
    use_gpu: bool | None = None
    save_history: bool = False
    history_frequency: int = 10
    convergence_steps: int = 3
    matrix_free: bool | None = None
    gain_tolerance: float | None = None
    gain_steps: int = 50
    cuda_devices: tuple[int, ...] | None = None
    cuda_graph: bool = False
    metal_preconditioner: bool = False
    cuda_graph_fallback: bool = False
    cuda_kcycle: bool = False
    cuda_fused_cg: bool = False
    cuda_solver_fallback: bool = True
    acceleration: str = "auto"
    solver: SolverSettings | None = None

    def __post_init__(self):
        if isinstance(self.solver, dict):
            object.__setattr__(self, "solver", SolverSettings(**self.solver))
        validate(self)
        if type(self.cuda_kcycle) is not bool or type(self.cuda_fused_cg) is not bool:
            raise ValueError("cuda_kcycle and cuda_fused_cg must be bool")
        if self.cuda_kcycle and (self.cuda_fused_cg or self.cuda_devices is not None):
            raise ValueError("cuda_kcycle requires single-device OC")
        experimental = self.cuda_kcycle or self.cuda_fused_cg
        if experimental and (not self.use_gpu or (self.matrix_free is not None and not self.matrix_free)):
            raise ValueError("cuda_kcycle and cuda_fused_cg require matrix-free CUDA")
        if type(self.cuda_solver_fallback) is not bool or (not experimental and not self.cuda_solver_fallback):
            raise ValueError("Disabling cuda_solver_fallback requires cuda_kcycle or cuda_fused_cg")
        if type(self.metal_preconditioner) is not bool or (self.metal_preconditioner and (
            self.use_gpu or (self.matrix_free is not None and not self.matrix_free)
        )):
            raise ValueError("metal_preconditioner requires the matrix-free CPU solver")
        if type(self.cuda_graph) is not bool or (self.cuda_graph and (
            not self.use_gpu or (self.matrix_free is not None and not self.matrix_free)
        )):
            raise ValueError("cuda_graph requires matrix-free CUDA")
        if type(self.cuda_graph_fallback) is not bool or (self.cuda_graph_fallback and not self.cuda_graph):
            raise ValueError("cuda_graph_fallback requires cuda_graph=True")
        devices = self.cuda_devices
        if devices is not None:
            if ((not self.use_gpu and self.acceleration != "cuda") or not isinstance(devices, (list, tuple)) or not devices
                    or any(type(d) is not int or d < 0 for d in devices)
                    or len(set(devices)) != len(devices)):
                raise ValueError("cuda_devices needs use_gpu=True and distinct nonnegative device IDs")
            object.__setattr__(self, "cuda_devices", tuple(devices))

    def to_dict(self):
        """Name the solver that None selects, so that a replay does not depend on the default."""
        record = asdict(self)
        for key in ("use_gpu", "matrix_free"):
            if isinstance(record[key], np.bool_):
                record[key] = bool(record[key])
        if self.matrix_free is None:
            record["matrix_free"] = True
        return record

    @classmethod
    def load(cls, path):
        """Read a saved settings.json. Pre-streak records used a single update."""
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("Expected a settings object")
        if "acceleration" in record:
            return cls(**record)
        if record.get("use_gpu") is None:
            record["use_gpu"] = False
        record.setdefault("convergence_steps", 1)
        # Files without a choice are older than the matrix-free default of their device.
        if record.get("metal_preconditioner") and record.get("matrix_free") is None:
            record["matrix_free"] = True
        if not record.get("use_gpu") and record.get("matrix_free") is None:
            record["matrix_free"] = False
        record.setdefault("matrix_free", False)
        return cls(**record)


@dataclass(frozen=True)
class Result:
    problem: Problem
    density: np.ndarray
    info: dict
    settings: OptimizationSettings
    problem_id: str
    execution: ExecutionRecord | None = field(default=None, repr=False)

    _stamp: tuple = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_stamp", self._signature())

    def _signature(self):
        return (
            hashlib.sha256(self.density.tobytes()).digest(),
            self.density.dtype,
            self.info["stop_reason"],
            self.info["penal"],
            self.info["projection_beta"],
            tuple(tuple(sorted(row.items())) for row in self.info.get("limits", ())),
        )

    @property
    def filtered_density(self):
        """Density after the filter and before the projection, as a new array.

        Use it as the initial_guess of another run. Without projection it equals density.
        """
        _check_unchanged(self)
        return unproject(self.density, self.info["projection_beta"])

    def export_stl(self, path, **kwargs):
        return export_stl(self.problem, self, path, **kwargs)

    def export_part(self, path, **options):
        """Save this design trimmed with the drawn part. See topo.export_part for the options."""
        from .finish import export_part

        return export_part(self.problem, self, path, **options)

    def stress(self, case=None, **options):
        """Von Mises stress at the nodes [y, x, z] of this design. See topo.stress."""
        from .finish import stress

        return stress(self.problem, self, case=case, **options)

    def summary(self, path=None, **options):
        """Weight and displacement of a saved file or of this design. See topo.summary for the options."""
        from .finish import summary

        out = summary(self.problem, self if path is None else path, **options)
        ends = {
            "maxloop": f"The run stopped after {self.info['iterations']} updates, before the design had settled.",
            "infeasible": "The design does not meet all of its limits.",
        }
        out["notes"] += [ends[reason] for reason in (self.info["stop_reason"],) if reason in ends]
        return out

    def draw(self, **options):
        """Draw this design on its problem. See topo.draw for the options."""
        from .drawing import draw

        return draw(self.problem, self, **options)


def _check_unchanged(result):
    if result._signature() != result._stamp:
        raise ValueError("Result changed. Pass the edited array as an external design")


class EvaluationReport(dict):
    """JSON-compatible assessment. External candidates have no optimization status."""

    @property
    def failed_limits(self):
        """Unmet limits by representation, including violations below the 2% screen."""
        return {k: [item for item in self[k] if not item["met"]]
                for k in ("physical_limits", "limits", "stl_limits", "mesh_limits")
                if any(not item["met"] for item in self.get(k, ()))}

    def _notice_new_failures(self):
        """In 0.9.0 only, flag violations missed by a passing cell check."""
        failures = self.failed_limits
        if not self.get("limits") or "limits" in failures:
            return
        if "stl_limits" in failures or "mesh_limits" in failures or (
            self["source"] == "density"
            and any(item["name"] != "volume" for item in failures.get("physical_limits", ()))
        ):
            warn_once("separate_limits")


def _boundary(problem, forces=None):
    return {
        "nodal_forces": problem.nodal_forces if forces is None else forces,
        "fixed_dofs": problem.fixed_dofs,
        "obstacle_mask": problem.obstacle_mask,
        "solid_mask": problem.solid_mask,
        "pitch": problem.domain.pitch,
    }


def _physics(problem, forces=None, volume_fraction=None):
    fraction = problem.volume_fraction if volume_fraction is None else volume_fraction
    return dict(**_boundary(problem, forces), **problem.material._elastic, volfrac=fraction)


def _assess(problem, rho, **options):
    """Assess a design in every load case and put the hardest case first.

    The lightest design has no volume to aim for, so its copies are compared with its own.
    """
    fraction = problem.volume_fraction
    if fraction is None:
        fraction = 1.0 if rho is None else float(rho[~problem.obstacle_mask].mean())
    if problem._weight_per_volume is not None:
        options["body_force"] = problem._weight_per_volume
    reports = {
        name: assess_design(rho, **options, **_physics(problem, forces, fraction))
        for name, forces in problem.cases.items()
    }
    if problem.volume_fraction is None:
        # The lightest design uses its own volume as a screening reference.
        # Only the problem's actual constraints belong in the limit checks.
        for report in reports.values():
            report.pop("physical_limits", None)
            report.pop("limits", None)
            report.pop("stl_limits", None)
    if not problem._load_cases:
        return next(iter(reports.values()))
    main = "stl" if rho is None else "physical"
    # A case that the design does not carry at all is harder than any other.
    hardest = max(
        reports, key=lambda name: reports[name][main].get("compliance") or (0.0 if rho is not None else np.inf)
    )
    unsolved = [n for n, r in reports.items() if any(
        r[k]["status"] != "solved" for k in ("physical", "binary", "stl") if k in r
    )]
    hardest = unsolved[0] if unsolved else hardest
    report = dict(reports[hardest], hardest_case=hardest)
    report["flags"] = list(dict.fromkeys(flag for r in reports.values() for flag in r["flags"]))
    report["cases"] = {
        name: {part: r[part] for part in ("physical", "binary", "stl") if part in r} for name, r in reports.items()
    }
    return report


def _all_solved(report, kind):
    """The hardest case can depend on a different representation of the part."""
    return all(case.get(kind, {}).get("status") == "solved" for case in report.get("cases", {"": report}).values())


def _limits_after(problem, report, cells, kind, penal, matrix_free, use_gpu):
    """Check every explicit limit on this representation in its own right."""
    from .core.general import Model

    if not (problem._limits or problem._own_limits) or cells is None:
        return
    if kind == "stl" and report["stl"].get("changed_cells") == 0 and "limits" in report:
        # Identical samples imply the same boundary value problem. Keep a
        # separate record but avoid another solve and duplicate flags.
        report["stl_limits"] = [dict(item) for item in report["limits"]]
        if "limit_solver" in report:
            report["stl_limit_solver"] = report["limit_solver"]
        return
    # The assembled CUDA evaluator handles one load at a time. Preserve its
    # existing CPU limit check and identify the solver used in the report.
    matrix_free_cuda = use_gpu and (matrix_free is None or matrix_free)
    model = Model(problem, OptimizationSettings(rmin=1.0, matrix_free=matrix_free, use_gpu=matrix_free_cuda))
    if _all_solved(report, kind):
        limits = model.report(cells.astype(float), penal)[2]
        report["limit_solver" if kind == "binary" else f"{kind}_limit_solver"] = model.solver
        broken = [li for li in limits if li["name"] != "volume" and li["value"] > 1.02 * li["at_most"]]
    else:  # the solid cells do not carry the load
        limits = broken = [
            {"name": li.name, "value": None, "at_most": li.at_most, "met": False} for li in model.limits
        ]
    if kind != "binary":
        report[f"{kind}_limits"] = limits
    if kind == "binary" or "binary" not in report:
        report["limits"] = limits
        if "stl_limit_solver" in report:
            report["limit_solver"] = report["stl_limit_solver"]
    if broken:
        report["flags"].append(f"{kind}.limits")


def optimize(problem, settings=None, *, initial_guess=None, callback=None):
    """Solve once. The result records the exact problem and actual final SIMP power.

    initial_guess is a density array [y, x, z] to start near, such as the filtered_density
    of an earlier Result or a design from another tool. See top3d for how it is used.
    """
    if isinstance(initial_guess, Result):
        raise TypeError("Pass result.filtered_density as initial_guess")
    settings = OptimizationSettings() if settings is None else settings
    problem.validate()
    problem._check_goal()
    screening = None
    if problem._upward or problem.obstacle_mask.any() or problem.solid_mask.any():
        screening = preflight(problem)
        if screening["issues"]:
            logging.getLogger(__name__).warning(
                "Preflight for one supported body: %s. Inspect topo.preflight(problem) before use.",
                ", ".join(screening["issues"]),
            )
    ident = problem.fingerprint()
    plan = for_problem(problem, settings)
    request = settings
    settings = effective(settings, plan)
    if not problem._classic:
        from .core.general import optimize_general

        density, info = optimize_general(
            problem, settings, initial_guess=initial_guess, callback=callback, reuse=plan.reuse,
            auto_method=request.use_gpu is None and (request.solver is None or request.solver.method == "auto"),
            standard_after=request.solver.standard_after if request.solver else None,
        )
        if screening is not None:
            info["preflight"] = screening
        if problem.fingerprint() != ident:
            raise ValueError("Problem changed during optimization")
        return Result(problem, density, info, request, ident, record_execution(settings, plan, info))
    options = asdict(settings)
    for key in ("cuda_fused_cg", "cuda_devices", "solver", "acceleration"):
        options.pop(key)
    density, info = top3d(
        *problem.domain.dimensions,
        disp_thres=0.5,
        **_physics(problem),
        **options,
        preserve_loads=False,
        preserve_supports=False,
        return_info=True,
        callback=callback,
        initial_guess=initial_guess,
    )
    if screening is not None:
        info["preflight"] = screening
    if problem.fingerprint() != ident:
        raise ValueError("Problem changed during optimization")
    return Result(problem, density, info, request, ident, record_execution(settings, plan, info))


def _field(problem, design):
    if isinstance(design, Result):
        if problem.fingerprint() != design.problem_id:
            raise ValueError("Result was produced for a different problem")
        _check_unchanged(design)
        design = design.density
    return _physical_density(design, shape=problem.domain.shape)


def export_stl(problem, design, path, *, threshold=0.5, smooth=False, preserve_boundaries=False,
               cell_faces=False):
    """Save a surface in world coordinates. Smoothing requires explicit opt-in.

    With cell_faces=True a binary field is saved as exposed voxel faces.
    This preserves the grid's steps and rejects nonmanifold contacts.
    """
    rho = _field(problem, design)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
    extra = {}
    if cell_faces and (smooth or preserve_boundaries or threshold != 0.5):
        raise ValueError("Cell faces are incompatible with smoothing or contour options")
    if preserve_boundaries:
        if not isinstance(design, Result) or not design.info["projection_beta"]:
            raise ValueError("Boundary interpolation requires a projected Result")
        extra = {
            "projection_beta": design.info["projection_beta"],
            "solid_mask": problem.solid_mask,
            "obstacle_mask": problem.obstacle_mask,
        }
    mesh = cell_surface(rho) if cell_faces else voxel_to_stl(
        rho, level=threshold, smooth_mesh=smooth, preserve_boundaries=preserve_boundaries, **extra
    )
    mesh.apply_scale(problem.domain.pitch)
    mesh.apply_translation(problem.domain.origin)
    if cell_faces:
        # Even distinct float64 vertices may collapse when stored in STL.
        rounding = np.spacing(np.abs(mesh.bounds).astype(np.float32))
        if not np.isfinite(rounding).all() or np.any(rounding >= problem.domain.pitch):
            raise ValueError("Grid pitch is too small for float32 STL coordinates at this origin")
    with Path(path).open("xb") as f:
        f.write(mesh.export(file_type="stl"))
    return mesh


def _check_mesh_volume(problem, report):
    """Keep sampled occupancy separate from the integral of the closed surface."""
    stl = report.get("stl", {})
    if "mesh_volume" not in stl:
        return
    mesh_cells = stl["mesh_volume"]
    budget = report["target_fraction"] * int(np.count_nonzero(~problem.obstacle_mask))
    stl.update(
        enclosed_volume=mesh_cells * problem.domain.pitch**3,
        target_volume=budget * problem.domain.pitch**3,
        relative_mesh_volume_error=mesh_cells / budget - 1,
    )
    if abs(stl["relative_mesh_volume_error"]) > 0.02:
        report["flags"].append("stl.mesh_volume")
    if problem.volume_fraction is not None:
        from .core.quality import _volume_limit

        size = int(np.count_nonzero(~problem.obstacle_mask))
        report["mesh_limits"] = [_volume_limit(dict(volume_fraction=mesh_cells / size), problem.volume_fraction)]


def evaluate(problem, design, *, stl_path=None, threshold=0.5, penal=None, use_gpu=False, matrix_free=None):
    """Assess a Result, an external physical density, or a world-frame STL.

    No filter or projection is applied. When only an STL is available, report
    geometric checks and grid work, with no continuous comparison baseline.
    """
    problem.validate()
    d = problem.domain
    ident = problem.fingerprint()
    output = EvaluationReport(problem_id=ident, unit=d.unit, threshold=threshold)
    if isinstance(design, (str, Path)):
        if stl_path is not None:
            raise ValueError("Supply one STL path")
        output["source"] = "stl"
        output.update(
            _assess(
                problem,
                None,
                threshold=threshold,
                stl_path=design,
                stl_origin=d.origin,
                use_gpu=use_gpu, matrix_free=matrix_free,
            )
        )
        cells = None
        if output["stl"]["status"] != "invalid_mesh":
            cells = sample_stl(design, d.shape, threshold=threshold, stl_origin=d.origin, pitch=d.pitch)[0]
        _limits_after(problem, output, cells, "stl", 3.0, matrix_free, use_gpu)
        if problem.volume_fraction is None:  # there is no volume to compare the file with
            output["flags"] = [flag for flag in output["flags"] if flag != "stl.volume"]
            return output
        _check_mesh_volume(problem, output)
        output._notice_new_failures()
        return output

    rho = _field(problem, design)
    output["source"] = "result" if isinstance(design, Result) else "density"
    power = design.info["penal"] if isinstance(design, Result) else 3.0
    if isinstance(design, Result) and penal is not None and penal != power:
        raise ValueError("Cannot compare a Result at a different SIMP exponent")
    output["penal"] = power if penal is None else penal
    violations = {
        "obstacle_intrusions": int(np.count_nonzero(rho[problem.obstacle_mask])),
        "missing_solid_cells": int(np.count_nonzero(rho[problem.solid_mask] != 1)),
    }
    if any(violations.values()):
        _resolve_backend(use_gpu, matrix_free)
        output.update(
            physical=dict(status="invalid_design", compliance=None, **violations),
            flags=["physical." + k for k, v in violations.items() if v],
        )
        return output
    output.update(
        _assess(
            problem,
            rho,
            threshold=threshold,
            stl_path=stl_path,
            stl_origin=d.origin,
            penal=power if penal is None else penal,
            use_gpu=use_gpu, matrix_free=matrix_free,
        )
    )
    _limits_after(problem, output, rho >= threshold, "binary", output["penal"], matrix_free, use_gpu)
    if stl_path is not None and (problem._limits or problem._own_limits):
        surface = output["stl"]
        if surface["status"] != "invalid_mesh":
            cells = sample_stl(stl_path, d.shape, threshold=threshold, stl_origin=d.origin, pitch=d.pitch)[0]
            _limits_after(problem, output, cells, "stl", output["penal"], matrix_free, use_gpu)
    if isinstance(design, Result) and design.info.get("limits"):
        output["physical_limits"] = [dict(item) for item in design.info["limits"]]
    elif problem._limits or problem._own_limits:
        if np.array_equal(rho, rho >= threshold) and _all_solved(output, "binary") and _all_solved(output, "physical"):
            output["physical_limits"] = [dict(item) for item in output["limits"]]
            if "limit_solver" in output:
                output["physical_limit_solver"] = output["limit_solver"]
        else:
            _limits_after(problem, output, rho, "physical", output["penal"], matrix_free, use_gpu)
    if isinstance(design, Result) and stl_path is not None:
        output["grid_verification"] = verification_summary(
            output, design.info["stop_reason"], require_stl=True
        )
    _check_mesh_volume(problem, output)
    output._notice_new_failures()
    if isinstance(design, Result):
        output["verification"] = verification_summary(
            output, design.info["stop_reason"], require_stl=stl_path is not None
        )
    return output


def compare(problem, designs, *, threshold=0.5, penal=None, use_gpu=False, matrix_free=None):
    """Evaluate without ranking, filtering failures or changing candidate densities."""
    _resolve_backend(use_gpu, matrix_free)
    if penal is None:
        powers = {d.info["penal"] for d in designs.values() if isinstance(d, Result)}
        if len(powers) > 1:
            raise ValueError("Different SIMP exponents. Compare density arrays at a common penal")
        penal = next(iter(powers), 3.0)
    return {
        name: evaluate(problem, design, threshold=threshold, penal=penal, use_gpu=use_gpu, matrix_free=matrix_free)
        for name, design in designs.items()
    }


def batch(problems, settings=None, *, callback=None):
    """Stream (name, result) pairs. The caller controls persistence and scheduling."""
    for name, problem in problems.items():
        yield name, optimize(problem, settings, callback=callback)
