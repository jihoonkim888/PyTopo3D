"""Compare the public API against scikit-fem on box grids and an exported STL.

From a source checkout with pip 25.1 or later, run
python -m pip install . --group validation
python -m scripts.verify_research_fem
"""

import json
import logging
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import skfem as fem
from skfem.models.elasticity import lame_parameters, linear_elasticity

import pytopo3d as topo

LENGTHS = np.array([12.0, 6.0, 8.0])  # mm
FORCE = np.array([13.0, -17.0, -100.0])  # N
MOMENT = np.array([-232.0, 1252.0, -243.0])  # N mm about (0,0,0)
YOUNG, POISSON = 73000.0, 0.27
TOL = 1e-8


def _close(actual, expected, *, absolute=False):
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0 if absolute else TOL,
        atol=TOL if absolute else 0,
        equal_nan=False,
    )


def _plane(mesh, element, x):
    # Exclude the bevels at the edges of the marching-cubes surface.
    boundary = mesh.boundary_facets()
    points = mesh.p[0, mesh.facets[:, boundary]]
    selected = boundary[np.all(np.abs(points - x) < 1e-10, axis=0)]
    if not selected.size:
        raise ValueError(f"No planar end surface at x={x}")
    return fem.FacetBasis(mesh, element, facets=selected, intorder=2)


def independent_solve(mesh, *, problem=None, density=None, pitch=None):
    """Build an independent stiffness, face traction and clamp from coordinates."""
    element = fem.ElementVector(mesh.elem())
    basis = fem.Basis(mesh, element, intorder=2)
    left = _plane(mesh, element, 0)
    right = _plane(mesh, element, LENGTHS[0])
    fixed = basis.get_dofs(facets=left.find).all()
    traction = FORCE / right.dx.sum()

    @fem.LinearForm
    def loading(v, w):
        return sum(t * vi for t, vi in zip(traction, v))

    force = fem.asm(loading, right)
    nodal = force[basis.nodal_dofs].T
    _close(nodal.sum(axis=0), FORCE, absolute=True)
    _close(np.cross(mesh.p.T, nodal).sum(axis=0), MOMENT, absolute=True)

    modulus = YOUNG
    if density is not None:
        # Match a Cartesian cell by location, independent of element order.
        cx, cy, cz = np.floor(mesh.p[:, mesh.t].mean(axis=1) / pitch).astype(int)
        rho = density[cy, cx, cz, None]
        modulus = YOUNG * (1e-9 + (1 - 1e-9) * rho**3)
        x, y, z = np.rint(mesh.p / pitch).astype(int)
        _close(problem.nodal_forces[y, x, z], nodal, absolute=True)
        constrained = np.isin(basis.nodal_dofs, fixed).T
        np.testing.assert_array_equal(problem.fixed_dofs[y, x, z], constrained)

    stiffness = fem.asm(linear_elasticity(*lame_parameters(modulus, POISSON)), basis)
    u = fem.solve(*fem.condense(stiffness, force, D=fixed))
    compliance = float(force @ u)
    if not np.isfinite(compliance) or compliance <= 0:
        raise ArithmeticError("Invalid external work")
    _close(u @ (stiffness @ u), compliance)
    residual = stiffness @ u - force
    reactions = np.zeros_like(force)
    reactions[fixed] = residual[fixed]
    imbalance = float(np.linalg.norm(residual - reactions) / np.linalg.norm(force))
    if imbalance > TOL:
        raise ArithmeticError(f"Large free residual {imbalance}")
    reaction_nodes = reactions[basis.nodal_dofs].T
    _close(reaction_nodes.sum(axis=0), -FORCE)
    _close(np.cross(mesh.p.T, reaction_nodes).sum(axis=0), -MOMENT)
    return {
        "elements": int(mesh.nelements),
        "volume_mm3": float(basis.dx.sum()),
        "fixed_area_mm2": float(left.dx.sum()),
        "loaded_area_mm2": float(right.dx.sum()),
        "free_residual": imbalance,
        "compliance_N_mm": compliance,
    }


def example(pitch, case):
    """Prescribe a design directly. No optimizer, filtering or initialization."""
    domain = topo.Box(*LENGTHS, pitch=pitch, unit="mm")
    nx, ny, nz = np.rint(LENGTHS / pitch).astype(int)
    y, x, z = np.indices((ny, nx, nz))
    density = np.ones(x.shape)
    if case == "graded":
        interior = (x > 0) & (x < nx - 1)
        density[interior] = (0.35 + 0.03 * x + 0.02 * y + 0.04 * z)[interior]
    elif case == "slot":
        density[:, 2:4, 1:3] = 0.0
    elif case != "solid":
        raise ValueError(case)
    problem = topo.Problem(
        domain=domain,
        material=topo.Material(young_modulus=YOUNG, poisson_ratio=POISSON),
        volume_fraction=float(density.mean()),
    )
    problem.fix(domain.faces("xmin"))
    problem.force(domain.faces("xmax"), total=FORCE)
    return problem, density


def check_hex(pitch, case):
    problem, density = example(pitch, case)
    axes = [np.arange(round(length / pitch) + 1) * pitch for length in LENGTHS]
    mesh = fem.MeshHex.init_tensor(*axes)
    reference = independent_solve(mesh, problem=problem, density=density, pitch=pitch)
    expected = reference["compliance_N_mm"]
    report = topo.evaluate(problem, density)
    actual = report["physical"]["compliance"]
    _close(actual, expected)
    _close(report["physical"]["volume_fraction"], density.mean())
    _close(report["physical"]["residual"], 0, absolute=True)
    if case != "graded":
        _close(report["binary"]["compliance"], expected)
        _close(report["binary"]["residual"], 0, absolute=True)
    return {
        "case": case,
        "pitch_mm": pitch,
        "solver": report["solver"],
        "scikit_fem": reference,
        "pytopo3d_N_mm": actual,
        "relative_error": abs(actual / expected - 1),
    }


def check_surface(path):
    import tetgen
    import trimesh

    problem, density = example(2.0, "slot")
    with redirect_stdout(sys.stderr):
        topo.export_stl(problem, density, path)
    report = topo.evaluate(problem, density, stl_path=path)
    _close(report["stl"]["changed_cells"], 0)
    # Identical centre samples exercise the same grid solve, not an independent mesh.
    _close(report["stl"]["compliance"], report["binary"]["compliance"])
    _close(report["stl"]["enclosed_volume"], 432)
    _close(report["stl"]["relative_mesh_volume_error"], -0.10)
    if "stl.mesh_volume" not in report["flags"]:
        raise AssertionError("Missing enclosed-volume warning")

    stl = trimesh.load_mesh(path, file_type="stl")
    if not stl.is_volume or stl.body_count != 1:
        raise ValueError("Expected one closed slotted cantilever")
    _close(stl.bounds, [np.zeros(3), LENGTHS], absolute=True)
    points, cells = tetgen.TetGen(stl.vertices, stl.faces).tetrahedralize(order=1)[:2]
    mesh = fem.MeshTet(points.T, cells.T)
    coarse = independent_solve(mesh)
    fine = independent_solve(mesh.refined())
    for result in (coarse, fine):
        _close(result["volume_mm3"], stl.volume)
        _close(result["fixed_area_mm2"], 24)
        _close(result["loaded_area_mm2"], 24)
    if fine["compliance_N_mm"] < (1 - TOL) * coarse["compliance_N_mm"]:
        raise ArithmeticError("Work decreased on the refined conforming mesh")
    return {
        "slot_grid_N_mm": report["stl"]["compliance"],
        "slot_changed_cells": report["stl"]["changed_cells"],
        "slot_cell_volume_mm3": float(density.sum() * 2.0**3),
        "slot_stl_volume_mm3": float(stl.volume),
        "tetrahedra": [coarse, fine],
    }


def main():
    logging.getLogger("pytopo3d").handlers[:] = [logging.StreamHandler()]
    logging.disable(logging.INFO)
    cases = [(2.0, "solid"), (1.0, "solid"), (2.0, "graded"), (2.0, "slot")]
    with TemporaryDirectory() as directory:
        summary = {
            "versions": {
                p: version(p) for p in ("scikit-fem", "tetgen", "trimesh", "scipy", "numpy")
            },
            "hex": [check_hex(*case) for case in cases],
            "surface": check_surface(Path(directory) / "slot.stl"),
        }
    print(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
