"""Independent checks on a physical density and its delivered geometry."""

from numbers import Real

import numpy as np

from pytopo3d.core.optimizer import _boundary, _evaluator, _resolve_backend
from pytopo3d.core.connectivity import _connectivity, _interfaces
from pytopo3d.core.physical import _physical_density
from pytopo3d.utils.assembly import body_forces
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
    elif result["load_path"] and result["unanchored_cells"]:
        # For gravity alone the list of external load nodes is empty.
        # Reaching all of them says nothing about rigid-body restraint.
        flags.append("unanchored_cells")
    for key in ("lost_support_patches", "obstacle_intrusions", "missing_solid_cells"):
        if result[key]:
            flags.append(key)
    if "shell_volumes" in result:
        if sum(v > 0 for v in result["shell_volumes"]) != 1:
            flags.append("multiple_bodies")
        if result["ambiguous_centres"]:
            flags.append("ambiguous_centres")
    return flags


def _read_stl(path, interfaces, obstacle, solids, threshold, stl_origin, pitch):
    try:
        cells, mesh = sample_stl(
            path, obstacle.shape, threshold=threshold, stl_origin=stl_origin, pitch=pitch
        )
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
    nodal_forces=None,
    fixed_dofs=None,
    stl_origin=None,
    pitch=1.0,
):
    """Check a grid STL or a world STL with explicit lower corner stl_origin."""
    ny, nx, nz = shape
    obstacle, _, _, force, free, fixed = _boundary(
        nx, ny, nz, obstacle_mask, force_field, support_mask, solid_mask,
        nodal_forces=nodal_forces, fixed_dofs=fixed_dofs,
    )
    interfaces = _interfaces(shape, free, fixed, force, nodal_support=fixed_dofs is not None)
    _, result = _read_stl(path, interfaces, obstacle, solid_mask, threshold, stl_origin, pitch)
    result["flags"] = _geometry_flags(result)
    return result


def _volume_limit(item, fraction):
    """Use the optimizer's upper bound independently of the 2% change screen."""
    from .general import MET

    value = item["volume_fraction"]
    return dict(name="volume", value=value, at_most=float(fraction), met=bool(value <= fraction * (1 + MET)))


def verification_summary(report, stop_reason, *, require_stl=False):
    """Separate iteration termination, geometry, reanalysis and study thresholds."""
    if "physical" not in report:
        raise ValueError("Optimizer verification requires an assessed density")
    cases = report.get("cases", {"": report}).values()
    parts = ("binary", "stl") if require_stl or "stl" in report else ("binary",)
    complete = all(name in case for case in cases for name in ("physical", *parts))
    outputs = [case[name] for case in cases for name in parts if name in case]
    geometry = complete and all(not _geometry_flags(item) for item in outputs) and "stl.changed_cells" not in report["flags"]
    solved = complete and all(
        item["status"] == "solved" and item["compliance"] is not None
        for case in cases
        for item in (case[name] for name in ("physical", *parts))
    )
    screens = [
        flag for flag in report["flags"] if flag.endswith((".gray", ".volume", ".compliance", ".mesh_volume"))
    ]
    # The 2% screening flags alone miss smaller violations of explicit limits.
    limits_met = all(
        item["met"]
        for key in ("physical_limits", "limits", "stl_limits", "mesh_limits")
        for item in report.get(key, ())
    )
    return dict(
        optimization=stop_reason,
        solver=report["solver"],
        stl_assessed="stl" in report,
        geometry_passed=geometry,
        reanalysis_passed=solved,
        limits_met=limits_met,
        screening_flags=screens,
        verified=(
            stop_reason in ("converged", "settled") and geometry and solved
            and limits_met and not report["flags"]
        ),
    )


def _stl_shape(nodal_forces, fixed_dofs, *cell_arrays):
    """Infer the original FE grid from the problem, never the STL bounds."""
    for field in (nodal_forces, fixed_dofs, *cell_arrays):
        if field is not None:
            shape = np.shape(field)[:3]
            if field is nodal_forces or field is fixed_dofs:
                shape = tuple(n - 1 for n in shape)
            if len(shape) == 3 and min(shape) > 0:
                return shape
            break
    raise ValueError("STL-only assessment requires a grid from loads, supports or masks")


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
    matrix_free=None,
    nodal_forces=None,
    fixed_dofs=None,
    young_modulus=1.0,
    poisson_ratio=0.3,
    pitch=1.0,
    stl_origin=None,
    body_force=None,
):
    """Return JSON-safe diagnostics for a physical field, binary cells and optional STL.

    Supply the original masks and loads, and the actual SIMP power of this
    iterate. No density filtering, projection, smoothing or island removal.
    The report is independent of optimizer convergence. Volume and compliance
    changes are fractions, relative to the target and physical field respectively.
    Supply pitch in consistent material units. Without stl_origin any STL
    remains in grid coordinates. With stl_origin=(x,y,z), the STL uses world
    coordinates and the same pitch. Mesh diagnostics remain in grid units.

    body_force is a force (x, y, z) on every unit of volume of the material, such as its
    weight. It acts on top of the other loads.

    With density=None, provide stl_path and at least one grid-shaped load,
    support or mask array. This assesses the imported cells once, with no
    continuous reference. Disconnected or mask-violating imports are flagged
    without a solve.
    """
    # An invalid STL can skip the lazy solve, but must still validate the request.
    _resolve_backend(use_gpu, matrix_free)
    for name, value in (("volfrac", volfrac), ("penal", penal), ("threshold", threshold)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if not (0 < volfrac <= 1 and penal >= 1 and 0 < threshold < 1):
        raise ValueError("Require 0 < volfrac <= 1, penal >= 1, 0 < threshold < 1")
    if density is None:
        if stl_path is None:
            raise ValueError("Provide a density or stl_path")
        shape = _stl_shape(
            nodal_forces, fixed_dofs, obstacle_mask, solid_mask, force_field, support_mask
        )
        rho = None
    else:
        rho = _physical_density(density).astype(float, copy=False)
        shape = rho.shape
    ny, nx, nz = shape
    acting = nodal_forces
    if body_force is not None:  # it is enough as the only load
        body_force = np.asarray(body_force, float)
        if body_force.shape != (3,) or not np.isfinite(body_force).all():
            raise ValueError("body_force must hold three finite numbers")
        if force_field is not None:
            raise ValueError("Next to a body_force give the other loads as nodal_forces")
        full = np.ones(shape) if obstacle_mask is None else (~obstacle_mask).astype(float)
        acting = body_forces(full, body_force, pitch) + (0.0 if nodal_forces is None else nodal_forces)
    obstacle, size, ndof, force, free, fixed = _boundary(
        nx, ny, nz, obstacle_mask, force_field, support_mask, solid_mask,
        nodal_forces=acting, fixed_dofs=fixed_dofs,
    )
    if body_force is not None:
        force = np.zeros_like(force) if nodal_forces is None else nodal_forces.transpose(2, 1, 0, 3).ravel().astype(float)
    interfaces = _interfaces(shape, free, fixed, force, nodal_support=fixed_dofs is not None)
    target = float(volfrac * size)
    flags = []
    report = dict(
        solver=None, threshold=float(threshold), target_fraction=float(volfrac), flags=flags
    )
    ev = None

    def solve(field):
        nonlocal ev
        if ev is None or body_force is not None:
            loads = force
            if body_force is not None:
                loads = force + body_forces(field, body_force, pitch).transpose(2, 1, 0, 3).ravel()
            # rmin=1 is the identity. Avoid FE assembly for rejected imports.
            ev, report["solver"] = _evaluator(
                shape, 1.0, obstacle, None, ndof, loads, free, use_gpu,
                young_modulus=young_modulus, poisson_ratio=poisson_ratio, pitch=pitch,
                matrix_free=matrix_free,
            )
        return _solve(ev, field, penal)

    def check(name, cells, result):
        flags.extend(name + "." + key for key in _geometry_flags(result))
        if cells is None:
            return result
        result.update(
            volume_fraction=float(cells.sum()) / size,
            relative_volume_error=float(cells.sum()) / target - 1,
        )
        if not result["load_path"] or (body_force is not None and result["unanchored_cells"]):
            result.update(status="disconnected", compliance=None)
        elif rho is None and (result["obstacle_intrusions"] or result["missing_solid_cells"]):
            result.update(status="invalid_design", compliance=None)
        else:
            result.update(solve(cells))
        if result["status"] == "solve_failed":
            flags.append(name + ".solve_failed")
        if abs(result["relative_volume_error"]) > 0.02:
            flags.append(name + ".volume")
        if rho is not None and physical["compliance"] and result["compliance"]:
            change = result["compliance"] / physical["compliance"] - 1
            result["relative_compliance_change"] = change
            if change > 0.10:
                flags.append(name + ".compliance")
        return result

    if rho is not None:
        if rho[obstacle].any() or (solid_mask is not None and np.any(rho[solid_mask] != 1)):
            raise ValueError("Physical density violates the supplied masks")
        physical = solve(rho)
        allowed = rho[~obstacle]
        physical.update(
            volume_fraction=float(allowed.mean()),
            gray_fraction=float(np.mean((allowed > 0.1) & (allowed < 0.9))),
            gray_index=float(np.mean(4 * allowed * (1 - allowed))),
        )
        if physical["status"] != "solved":
            flags.append("physical.solve_failed")
        if physical["gray_fraction"] >= 0.05:
            flags.append("physical.gray")
        if abs(physical["volume_fraction"] / volfrac - 1) > 0.02:
            flags.append("physical.volume")
        report.update(physical=physical, penal=float(penal), physical_limits=[_volume_limit(physical, volfrac)])
        binary = rho >= threshold
        report["binary"] = check("binary", binary, _geometry(binary, interfaces, obstacle, solid_mask))
        report["thresholds"] = {
            str(t): _connectivity(rho >= t, interfaces)
            for t in sorted({0.4, 0.5, 0.6, float(threshold)})
        }
        signatures = {
            (item["components"], item["load_path"], item["missing_load_nodes"],
             item["lost_support_patches"])
            for item in report["thresholds"].values()
        }
        report["threshold_sensitive"] = len(signatures) > 1
    if stl_path is not None:
        cells, result = _read_stl(
            stl_path, interfaces, obstacle, solid_mask, threshold, stl_origin, pitch
        )
        if rho is not None and cells is not None:
            result["changed_cells"] = int((cells != binary).sum())
            if result["changed_cells"]:
                flags.append("stl.changed_cells")
        report["stl"] = check("stl", cells, result)
        if "volume_fraction" in report["stl"]:
            report["stl_limits"] = [_volume_limit(report["stl"], volfrac)]
    solid = report["binary"] if rho is not None else report["stl"]
    if "volume_fraction" in solid:
        report["limits"] = [_volume_limit(solid, volfrac)]
    return report
