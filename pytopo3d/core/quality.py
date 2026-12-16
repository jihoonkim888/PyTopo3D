"""Independent, opt-in checks on a physical density and its delivered geometry."""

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

    def check(name, cells):
        result = _connectivity(cells, interfaces)
        result.update(
            volume_fraction=float(cells.sum()) / size,
            relative_volume_error=float(cells.sum()) / target - 1,
            obstacle_intrusions=int(cells[obstacle].sum()),
            missing_solid_cells=int((~cells[solid_mask]).sum()) if solid_mask is not None else 0,
        )
        if not result["load_path"]:
            result.update(status="disconnected", compliance=None)
        else:
            result.update(_solve(ev, cells, penal))
        if result["status"] != "solved":
            flags.append(name + "." + result["status"])
        if result["components"] != 1:
            flags.append(name + ".components")
        for key in ("lost_support_patches", "obstacle_intrusions", "missing_solid_cells"):
            if result[key]:
                flags.append(name + "." + key)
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
        binary=check("binary", binary),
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
        try:
            cells, mesh = sample_stl(stl_path, rho.shape)
        except (OSError, ValueError, IndexError, TypeError, RuntimeError) as exc:
            report["stl"] = dict(status="invalid_mesh", error=str(exc), compliance=None)
            flags.append("stl.invalid_mesh")
        else:
            report["stl"] = dict(
                check("stl", cells), **mesh, changed_cells=int((cells != binary).sum())
            )
            if sum(v > 0 for v in mesh["shell_volumes"]) != 1:
                flags.append("stl.multiple_bodies")
            if mesh["ambiguous_centres"]:
                flags.append("stl.ambiguous_centres")
    return report
