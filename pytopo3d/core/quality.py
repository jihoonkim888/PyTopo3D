"""Independent checks on a physical density and its delivered geometry."""

from numbers import Real

import numpy as np

from pytopo3d.core.optimizer import _boundary, _evaluator
from pytopo3d.core.connectivity import _connectivity, _interfaces
from pytopo3d.utils.stl_sampling import sample_stl


def _solve(ev, rho, penal):
    try:
        compliance = ev.evaluate(ev.xp.asarray(rho, dtype=float), penal)[0]
        return dict(status="solved", compliance=compliance, residual=ev.residual)
    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(status="solve_failed", error=str(exc), compliance=None)


def _geometry(cells, interfaces, obstacle, solids):
    result = _connectivity(cells, interfaces)
    result.update(
        obstacle_intrusions=int(cells[obstacle].sum()),
        missing_solid_cells=int((~cells[solids]).sum()) if solids is not None else 0,
    )
    return result


def _geometry_flags(result):
    if result.get("status") == "invalid_mesh":
        return ["invalid_mesh"]
    flags = []
    if not result["load_path"]:
        flags.append("disconnected")
    if result["components"] != 1:
        flags.append("components")
    for key in ("lost_support_patches", "obstacle_intrusions", "missing_solid_cells"):
        if result[key]:
            flags.append(key)
    if "shell_volumes" in result:
        if sum(v > 0 for v in result["shell_volumes"]) != 1:
            flags.append("multiple_bodies")
        if result["ambiguous_centres"]:
            flags.append("ambiguous_centres")
    return flags


def _read_stl(path, interfaces, obstacle, solids, threshold):
    try:
        cells, mesh = sample_stl(path, obstacle.shape, threshold=threshold)
    except (OSError, ValueError, IndexError, TypeError, RuntimeError) as exc:
        return None, dict(status="invalid_mesh", error=str(exc), compliance=None)
    return cells, dict(_geometry(cells, interfaces, obstacle, solids), **mesh)


def inspect_stl(
    path,
    shape,
    *,
    threshold=0.5,
    obstacle_mask=None,
    force_field=None,
    support_mask=None,
    solid_mask=None,
):
    """Check exported geometry on the original [y,x,z] grid without a stiffness solve."""
    ny, nx, nz = shape
    obstacle, _, _, force, free, fixed = _boundary(
        nx, ny, nz, obstacle_mask, force_field, support_mask, solid_mask
    )
    interfaces = _interfaces(shape, free, fixed, force)
    _, result = _read_stl(path, interfaces, obstacle, solid_mask, threshold)
    result["flags"] = _geometry_flags(result)
    return result


def verification_summary(report, stop_reason, *, require_stl=False):
    """Separate iteration termination, geometry, reanalysis and study thresholds."""
    outputs = [report["binary"]]
    if "stl" in report:
        outputs.append(report["stl"])
    complete = not require_stl or "stl" in report
    geometry = complete and all(not _geometry_flags(item) for item in outputs)
    solved = complete and all(
        item["status"] == "solved" and item["compliance"] is not None
        for item in [report["physical"], *outputs]
    )
    screens = [
        flag for flag in report["flags"] if flag.endswith((".gray", ".volume", ".compliance"))
    ]
    return dict(
        optimization=stop_reason,
        solver=report["solver"],
        stl_assessed="stl" in report,
        geometry_passed=geometry,
        reanalysis_passed=solved,
        screening_flags=screens,
        verified=stop_reason == "converged" and geometry and solved and not report["flags"],
    )


def assess_design(
    density,
    *,
    volfrac,
    penal=3.0,
    threshold=0.5,
    obstacle_mask=None,
    force_field=None,
    support_mask=None,
    solid_mask=None,
    stl_path=None,
    use_gpu=False,
):
    """Return JSON-safe diagnostics for a physical field, binary cells and optional STL.

    Supply the original masks and loads, and the actual SIMP power of this
    iterate. No density filtering, projection, smoothing or island removal.
    The report is independent of optimizer convergence. Volume and compliance
    changes are fractions, relative to the target and physical field respectively.
    """
    for name, value in (("volfrac", volfrac), ("penal", penal), ("threshold", threshold)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if not (0 < volfrac <= 1 and penal >= 1 and 0 < threshold < 1):
        raise ValueError("Require 0 < volfrac <= 1, penal >= 1, 0 < threshold < 1")
    rho = np.asarray(density)
    if (
        rho.ndim != 3
        or not rho.size
        or rho.dtype.kind not in "biuf"
        or not np.isfinite(rho).all()
        or rho.min() < -1e-12
        or rho.max() > 1 + 1e-12
    ):
        raise ValueError("density must be a finite 3-D physical field in [0, 1]")
    rho = np.clip(rho.astype(float), 0.0, 1.0)
    ny, nx, nz = rho.shape
    obstacle, size, ndof, force, free, fixed = _boundary(
        nx, ny, nz, obstacle_mask, force_field, support_mask, solid_mask
    )
    if rho[obstacle].any() or (solid_mask is not None and np.any(rho[solid_mask] != 1)):
        raise ValueError("Physical density violates the supplied masks")
    interfaces = _interfaces(rho.shape, free, fixed, force)
    # rmin=1 is the identity. No new mapping of the physical field is applied.
    ev, solver = _evaluator(rho.shape, 1.0, obstacle, None, ndof, force, free, use_gpu)
    physical = _solve(ev, rho, penal)
    allowed = rho[~obstacle]
    physical.update(
        volume_fraction=float(allowed.mean()),
        gray_fraction=float(np.mean((allowed > 0.1) & (allowed < 0.9))),
        gray_index=float(np.mean(4 * allowed * (1 - allowed))),
    )
    target = float(volfrac * size)
    binary = rho >= threshold
    flags = []
    if physical["status"] != "solved":
        flags.append("physical.solve_failed")
    if physical["gray_fraction"] >= 0.05:
        flags.append("physical.gray")
    if abs(physical["volume_fraction"] / volfrac - 1) > 0.02:
        flags.append("physical.volume")

    def check(name, cells, result):
        flags.extend(name + "." + key for key in _geometry_flags(result))
        if cells is None:
            return result
        result.update(
            volume_fraction=float(cells.sum()) / size,
            relative_volume_error=float(cells.sum()) / target - 1,
        )
        if not result["load_path"]:
            result.update(status="disconnected", compliance=None)
        else:
            result.update(_solve(ev, cells, penal))
        if result["status"] == "solve_failed":
            flags.append(name + ".solve_failed")
        if abs(result["relative_volume_error"]) > 0.02:
            flags.append(name + ".volume")
        if physical["compliance"] and result["compliance"]:
            change = result["compliance"] / physical["compliance"] - 1
            result["relative_compliance_change"] = change
            if change > 0.10:
                flags.append(name + ".compliance")
        return result

    report = dict(
        solver=solver,
        threshold=float(threshold),
        penal=float(penal),
        target_fraction=float(volfrac),
        physical=physical,
        binary=check("binary", binary, _geometry(binary, interfaces, obstacle, solid_mask)),
        thresholds={
            str(t): _connectivity(rho >= t, interfaces)
            for t in sorted({0.4, 0.5, 0.6, float(threshold)})
        },
        flags=flags,
    )
    report["threshold_sensitive"] = (
        len(
            {
                (
                    item["components"],
                    item["load_path"],
                    item["missing_load_nodes"],
                    item["lost_support_patches"],
                )
                for item in report["thresholds"].values()
            }
        )
        > 1
    )
    if stl_path is not None:
        cells, result = _read_stl(stl_path, interfaces, obstacle, solid_mask, threshold)
        if cells is not None:
            result["changed_cells"] = int((cells != binary).sum())
        report["stl"] = check("stl", cells, result)
    return report
