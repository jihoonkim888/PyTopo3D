"""Check parts from export_part, and the displacement that summary reports, on a bracket with bolt holes.

The bracket is the one of docs/lighten-a-part.md. Each run solves it at one pitch and prints a
JSON record. --finer repeats the analysis of the saved part on a finer grid. --tets repeats it
with quadratic tetrahedra that fill the saved surface, an analysis without any grid.
--random saves random parts instead and needs neither CAD nor the validation group.

    python -m pip install -e ".[cad]" --group validation cadquery  # pip 25.1 or later
    python scripts/verify_parts.py --pitch 4 --out parts-4 --finer 1 --tets
    python scripts/verify_parts.py --random 400
"""

import argparse
import json
import logging
import tempfile
import warnings
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter

import pytopo3d as topo

FORCE, MODULUS, POISSON = 490.0, 70000.0, 0.33  # N, N/mm², aluminum


def boolean(kind, *meshes):
    return getattr(trimesh.boolean, kind)(list(meshes), engine="manifold")


def bracket():
    import cadquery as cq

    plate = cq.Workplane("YZ").rect(80, 80).extrude(12)
    arm = (
        cq.Workplane("XZ", origin=(0, 22, 0))
        .polyline([(12, -35), (12, 25), (132, 25), (132, -1)]).close().extrude(44)
    )
    bolts = cq.Workplane("YZ").rect(60, 60, forConstruction=True).vertices().circle(3.3).extrude(12)
    pin = cq.Workplane("XZ", origin=(0, 22, 0)).center(120, 12).circle(6).extrude(44)
    return plate.union(arm).cut(bolts).cut(pin)


def problem(pitch):
    part = topo.from_cad(bracket(), pitch=pitch)
    p = topo.Problem(part, volume_fraction=0.5, material=topo.Material(MODULUS, POISSON))
    seat = part.faces(type="cylinder", radius=6)
    p.fix(part.faces("xmin"))
    p.force(seat, total=(0, 0, -FORCE))
    p.preserve(part.faces("xmin"), depth=12)
    p.preserve(seat, depth=6)
    return p


def widest_bolts(mesh):
    """Diameter of the widest straight bolt through each of the four holes of the plate."""
    free = []
    for y in (-30, 30):
        for z in (-30, 30):
            least = np.inf
            for depth in np.linspace(0.5, 11.5, 12):
                cut = trimesh.intersections.mesh_plane(mesh, [1, 0, 0], [depth, 0, 0])
                a, b = np.moveaxis(cut[:, :, 1:] - [y, z], 1, 0)
                along = b - a
                length = np.maximum((along**2).sum(1), 1e-30)
                t = np.clip(-(a * along).sum(1) / length, 0, 1)
                least = min(least, np.linalg.norm(a + t[:, None] * along, axis=1).min())
            free.append(round(2 * least, 2))
    return free


def fill(meshes, size):
    """Tetrahedra that fill one surface, which can be given in more than one way.

    The trimmed surface has narrow triangles. A strict quality bound would refine them away
    at the price of ten times as many cells. TetGen can stop with an internal error at one
    bound and not at the next, or for the corners of the file and not for those in memory.
    """
    import tetgen

    for mesh in meshes:
        for ratio in (5, 4, 6, 3):
            try:
                return tetgen.TetGen(mesh.vertices, mesh.faces).tetrahedralize(
                    switches=f"pq{ratio}/0a{size**3 / 8:g}Q"
                )[:2]
            except RuntimeError as exc:
                error = exc
    raise error


def tetrahedra(meshes, size):
    """Mean displacement of the pin seat along the load, on quadratic tetrahedra."""
    import skfem as fem
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    from pytopo3d.utils.solver import get_solver

    points, cells = fill(meshes, size)
    solid = fem.MeshTet(points.T, cells.T)
    element = fem.ElementVector(fem.ElementTetP2())
    basis = fem.Basis(solid, element, intorder=2)
    stiffness = linear_elasticity(*lame_parameters(MODULUS, POISSON)).assemble(basis).tocsr()
    rim = solid.boundary_facets()
    x, y, z = solid.p[:, solid.facets[:, rim]]
    back = rim[(np.abs(x) < 1e-3).all(0)]
    seat = rim[((np.abs(np.hypot(x - 120, z - 12) - 6) < 2e-2) & (np.abs(y) < 22.01)).all(0)]
    surface = fem.FacetBasis(solid, element, facets=seat, intorder=3)
    area = surface.dx.sum()
    load = fem.LinearForm(lambda v, w: -FORCE / area * v[2]).assemble(surface)
    held = basis.get_dofs(back).all()
    free = np.setdiff1d(np.arange(len(load)), held)
    u = np.zeros(len(load))
    u[free] = get_solver()[0](stiffness[free][:, free].tocsr(), load[free])
    move = np.linalg.norm(u[basis.nodal_dofs], axis=0).max()
    return {
        "tetrahedra": int(solid.t.shape[1]),
        "volume_cm3": float(basis.dx.sum() / 1000),
        "deflection": float(load @ u / FORCE),
        "largest_displacement": float(move),
    }


def study(pitch, out, finer, tets):
    out.mkdir(parents=True)  # before the solve, so that an old folder does not cost a result
    p = problem(pitch)
    # The same filter radius of 6 mm on every grid.
    settings = topo.OptimizationSettings(
        rmin=max(6 / pitch, 1.5), projection=True, continuation_interval=20
    )
    result = topo.optimize(p, settings)
    raw = result.export_stl(out / "raw.stl")
    part = result.export_part(out / "part.stl")
    np.save(out / "density.npy", result.density)
    keys = ("volume_cm3", "deflection", "largest_displacement")
    report = result.summary(out / "part.stl", g_per_cm3=2.7)
    record = {
        "pitch": pitch,
        "stop_reason": result.info["stop_reason"],
        "updates": result.info["iterations"],
        "flags": topo.evaluate(p, result)["flags"],
        "bolts_raw": widest_bolts(raw),
        "bolts_part": widest_bolts(part),
        "outside_original_cm3": report["outside_original_cm3"],
        "missing_kept_cells": report["missing_kept_cells"],
        "original": {k: report["original"][k] for k in keys},
        "part": {k: report["design"][k] for k in keys},
    }
    if finer:
        fine = topo.summary(problem(finer), out / "part.stl")
        record[f"on_{finer:g}_mm"] = {n: {k: fine[n][k] for k in keys} for n in ("original", "design")}
    if tets:
        record["on_tetrahedra"] = {
            "original": tetrahedra([p.domain.part], tets),
            "part": tetrahedra([trimesh.load(out / "part.stl"), part], tets),
        }
    (out / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))


def random_body(g, whole):
    """A block with round holes, often joined with a turned one. Whole sizes are how people draw."""
    size = g.integers(8, 24, 3).astype(float) if whole else g.uniform(20, 60, 3)
    body = trimesh.creation.box(bounds=[[0, 0, 0], size])
    if g.random() < 0.5:
        if whole:
            low = np.array([g.integers(0, s - 2) for s in size])
            high = np.array([g.integers(a + 2, s + 1) for a, s in zip(low, size)])
            axis = g.integers(3)
            low[axis], high[axis] = size[axis] - g.integers(1, 5), size[axis] + 1
            body = boolean("difference", body, trimesh.creation.box(bounds=[low, high]))
        else:
            turned = trimesh.creation.box(extents=g.uniform(10, 40, 3))
            turned.apply_transform(trimesh.transformations.random_rotation_matrix(g.random(3)))
            body = boolean("union", body, turned.apply_translation(size * g.uniform(0.2, 0.8, 3)))
    for _ in range(g.integers(1, 5)):
        axis, ends = g.integers(3), np.tile(size * g.uniform(0.2, 0.8, 3), (2, 1))
        radius = g.integers(2, 7) / 2 if whole else g.uniform(1.2, 5)
        ends = np.round(ends) if whole else ends
        ends[:, axis] = -99, 199
        body = boolean("difference", body, trimesh.creation.cylinder(radius, segment=ends, sections=48))
    move = g.uniform(-50, 50, 3)
    return body.apply_translation(np.round(move) if whole else move)


def random_parts(count, seed):
    """Half of the parts have whole sizes on a 1 mm grid. The others are turned, on any grid."""
    tally = dict.fromkeys(("closed_and_inside", "touching_themselves", "not_read"), 0)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for number in range(seed, seed + count):
            g = np.random.default_rng(number)
            whole = bool(g.random() < 0.5)
            random_body(g, whole).export(folder / "body.stl")
            try:
                part = topo.load_stl(folder / "body.stl", pitch=1.0 if whole else g.uniform(1.5, 4.5))
            except ValueError:  # it touches itself, or a face runs through the centres of cells
                tally["not_read"] += 1
                continue
            rho = gaussian_filter(g.random(part.shape), g.uniform(0.6, 2.5))
            middle = np.median(rho[part.inside])
            kind = g.choice(["plain", "projected", "full or empty"])
            if kind == "plain":
                rho = (rho - rho.min()) / np.ptp(rho)
            elif kind == "projected":
                rho = 0.5 + np.tanh(g.choice([8, 16]) * (rho - middle)) / 2
            else:
                rho = (rho >= middle).astype(float)
            p = topo.Problem(part, volume_fraction=1.0)
            p.fixed_dofs[0] = True
            p.nodal_forces[-1, ..., 2] = -1
            path = folder / f"{number}.stl"
            with warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always", UserWarning)
                mesh = topo.export_part(p, rho * part.inside, path)
            touches = any("touches itself" in str(w.message) for w in told)
            beyond = boolean("difference", mesh, part.part)
            if not (mesh.is_volume and (touches or trimesh.load(path).is_volume)):
                raise AssertionError(f"part {number} is not closed")
            if not beyond.is_empty and beyond.volume > 1e-6 * part.part.volume:
                raise AssertionError(f"part {number} reaches outside the drawn part")
            path.unlink()
            tally["touching_themselves" if touches else "closed_and_inside"] += 1
    print(json.dumps(tally))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--pitch", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=Path("parts"), help="a new folder for the files")
    parser.add_argument("--finer", type=float, help="pitch of the grid for the second analysis")
    parser.add_argument(
        "--tets", type=float, nargs="?", const=6.0, help="size of the tetrahedra in mm (default 6)"
    )
    parser.add_argument("--random", type=int, metavar="COUNT")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    if options.random:
        random_parts(options.random, options.seed)
    else:
        study(options.pitch, options.out, options.finer, options.tets)
