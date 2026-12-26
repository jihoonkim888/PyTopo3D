"""Save a design as a part, and tell what it weighs and how far it gives.

The density is carried past the edge of the grid, contoured once and trimmed once with
the drawn shape. Every face and hole that the design reaches is then the drawn one.
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label
from scipy.spatial import cKDTree

from .core.connectivity import _connectivity, _interfaces
from .core.optimizer import _boundary, _evaluator, _warn
from .core.stress import CLEAR, largest_stress, nodal_stress
from .geometry import Box
from .utils.assembly import incident_nodes
from .utils.later import Later
from .utils.stl_sampling import drop_collapsed, occupied

trimesh = Later("trimesh")
MARGIN = 2  # cells around the shape, so that no edge of the contour is left on it
MOST_FACETS = 100_000  # of a STEP file, which then has about 200 MB
MOST_CELLS = 2e8  # of the enlarged grid, which then takes about 6 GB
NEAR = 0.01  # cells. Rounding and the facets of round faces reach this far from a surface
TOUCHING = generate_binary_structure(3, 2)  # cells with a common edge


# The part -----------------------------------------------------------------------------


def _bodies(mesh, made=False):
    """The separate bodies of a closed mesh, smallest first, each with its own cavities."""
    return [trimesh.util.concatenate(b) if len(b) > 1 else b[0] for b in _surfaces(mesh, made)]


def _surfaces(mesh, made=False):
    """The surfaces of every body, smallest body first, each followed by those of its cavities.

    made says that this module made the mesh. Its inner shells are cavities, while those of
    a file can also be bodies that are inside out.
    """
    shells = sorted(mesh.split(only_watertight=False, repair=False), key=lambda m: abs(m.volume))
    bodies = [[m] for m in shells if m.volume > 0]
    holes = [m for m in shells if m.volume < 0]
    if holes and not made and _beyond(holes, [b[0] for b in bodies]) > 1e-6 * mesh.volume:
        raise ValueError("A body of the surface is inside out. Repair it in a CAD or mesh program")
    for hole in holes:
        low, high = hole.bounds
        around = [b for b in bodies if (b[0].bounds[0] <= low).all() and (high <= b[0].bounds[1]).all()]
        # Bodies can overlap a cavity of another one. It belongs to the smallest that holds all of it.
        while len(around) > 1 and _beyond([hole], [around[0][0]]) > -1e-6 * hole.volume:
            del around[0]
        (around or bodies[-1:])[0].append(hole)
    return bodies


def _beyond(holes, bodies):
    """The volume of cavities that lies outside all of some bodies."""
    solid = trimesh.util.concatenate(holes)
    solid.invert()
    rest = trimesh.boolean.difference([solid, *bodies], engine="manifold", check_volume=False)
    return 0.0 if rest.is_empty else rest.volume


def _joined(mesh):
    """A closed mesh whose bodies do not overlap, and their number."""
    bodies = _bodies(mesh)
    low, high = np.moveaxis([m.bounds for m in bodies], 1, 0)
    meet = (low[:, None] <= high).all(-1)
    if (meet & meet.T).sum() > len(bodies):  # some boxes meet, not only each with itself
        mesh = trimesh.boolean.union(bodies, engine="manifold")
        bodies = _bodies(mesh, made=True)
    return mesh, len(bodies)


def _closed(shape, domain):
    """A mesh, CAD solid, STEP or STL file as one closed mesh in the coordinates of the domain."""
    if isinstance(shape, (str, Path)):
        path = Path(shape)
        if path.suffix.lower() in (".step", ".stp"):
            from .cad import read_step

            shape = read_step(path)
        else:
            shape = drop_collapsed(trimesh.load_mesh(path))
    if not isinstance(shape, trimesh.Trimesh):
        from .cad import surface_mesh

        shape = surface_mesh(shape, unit=domain.unit, tolerance=domain.pitch / 200)
    if not shape.is_volume:
        raise ValueError("trim_to must be one closed surface that faces outwards")
    return _joined(shape)[0]


def _shape(domain, full, trim_to):
    """What the design is trimmed with. full are the cells with material."""
    if trim_to is None:
        if domain.part is not None:
            if not domain.part.is_volume:
                raise ValueError(
                    "The surface of the CAD part has gaps. Save it as STL in a CAD program "
                    "and pass the file as trim_to"
                )
            return _joined(domain.part)[0]
        if isinstance(domain, Box):
            return trimesh.creation.box(bounds=domain.bounds)
        message = "This grid does not know the part it was made from. Pass it as trim_to"
        # A part can fill its grid and still have holes, if they are narrower than a cell.
        if domain.inside.all():
            message += ", or trimesh.creation.box(bounds=problem.domain.bounds) for a plain block"
        raise ValueError(message)
    shape = _closed(trim_to, domain)
    # Another unit or another place shows in the cells. The shape may cut into the grid and
    # reach beyond it, but between the two it must not hold cells that the grid leaves out.
    if (shape.extents / domain.pitch > np.array(domain.dimensions) + 2).all():
        raise ValueError("trim_to is larger than the grid along x, y and z. Check its unit")
    # The facets of another file of the same part can lie some way beside its round faces.
    least, most = _least_and_most(shape, domain, 0.2)
    lost = 1 - np.count_nonzero(most & full) / np.count_nonzero(full)
    if lost >= 0.5:
        raise ValueError(f"trim_to cuts off {100 * lost:.0f}% of the design. Check its place and unit")
    if lost > 0.02:
        _warn(f"trim_to cuts off {100 * lost:.0f}% of the design. Check its place and unit")
    extra = np.count_nonzero(least & ~domain.inside)
    if extra:
        raise ValueError(
            f"trim_to holds {extra} cells that the grid leaves out. "
            "Pass the shape that the grid was made from"
        )
    return shape


def _cells(mesh, domain, move=0.0):
    """Cells whose centre lies in a mesh, which can be moved by a part of a cell."""
    return occupied((mesh.triangles - domain.origin) / domain.pitch + move, domain.dimensions)


def _least_and_most(mesh, domain, reach=NEAR):
    """Cells whose centre lies in every, and in any, of eight slightly moved copies of a mesh.

    The copies are moved along the diagonals of a cell, both ways. So a centre that lies
    about on the surface is in some of them, whatever the direction of the surface.
    """
    ways = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]) * reach
    least, most = np.ones(domain.shape, bool), np.zeros(domain.shape, bool)
    for way in (*ways, *-ways):
        cells = _cells(mesh, domain, way)
        least &= cells
        most |= cells
    return least, most


def _carry(domain, density, level, empty, shape):
    """The density on a larger grid, and the number of cells added in front.

    A cell outside the part takes the density of the nearest cell of the part, so that the
    surface of the design runs straight on past the drawn faces. In a narrow gap or a corner
    a cell can be as near to material as to an empty cell of the part. It gets the value
    empty, just under the level. The surface then passes its centre, which is beyond the
    drawn face on the one side and leaves no skin on the other.
    """
    low, high = (shape.bounds - domain.origin) / domain.pitch
    before = np.maximum(MARGIN - np.floor(low + 1e-6), MARGIN).astype(int)
    after = np.maximum(np.ceil(high - 1e-6) - domain.dimensions + MARGIN, MARGIN).astype(int)
    if np.prod(before + domain.dimensions + after, dtype=float) > MOST_CELLS:
        raise ValueError("trim_to is far larger than the grid. Check its unit")
    pads = [(before[i], after[i]) for i in (1, 0, 2)]
    rho, inside = np.pad(density, pads), np.pad(domain.inside, pads)
    full = inside & (rho > level)
    far, there = distance_transform_edt(~full, return_indices=True)
    out = rho[tuple(there)]
    bare = inside & ~full
    if bare.any():
        near, here = distance_transform_edt(~bare, return_indices=True)
        out = np.where(near < far - 1e-9, rho[tuple(here)], out)
        out[abs(near - far) <= 1e-9] = empty
    return out, before


def _contour(domain, density, threshold, shape):
    from skimage.measure import marching_cubes

    # Halfway between a full and an empty cell the surface would run along the face between
    # them, where drawn faces often lie, and leave cracks. So it runs a hair outside, and no
    # cell comes close to its level, which would leave several points in one place.
    gap = min(1e-3, threshold / 4)
    level, empty = threshold - gap, threshold - 2 * gap
    density = np.where((density > empty) & (density < threshold), empty, density)
    rho, before = _carry(domain, density, level, empty, shape)
    field = np.pad(rho.swapaxes(0, 1), 1).astype(np.float32)
    vertices, faces, *_ = marching_cubes(field, level, gradient_direction="ascent")
    vertices = (vertices.astype(float) - 0.5 - before) * domain.pitch + domain.origin
    return trimesh.Trimesh(vertices, faces, process=False)


def _held(problem, body):
    """Whether a load or a support acts on a body, inside it or within a cell of its corners."""
    d = problem.domain
    acting = problem.fixed_dofs.any(-1) | problem._loaded
    nodes = np.argwhere(acting)[:, [1, 0, 2]]
    low, high = (body.bounds - d.origin) / d.pitch
    nodes = nodes[((nodes >= low - 1) & (nodes <= high + 1)).all(1)]
    if not len(nodes):
        return False
    if cKDTree(d.origin + nodes * d.pitch).query(body.vertices)[0].min() <= d.pitch:
        return True
    return bool((incident_nodes(_least_and_most(body, d)[1]) & acting).any())


def _pieces(problem, mesh):
    """Leave out loose pieces that no load or support touches, and report the others."""
    bodies = _bodies(mesh, made=True)[::-1]
    kept = [m for m in bodies if _held(problem, m)]
    if not kept:
        _warn("No load or support touches the design")
        kept = bodies
    loose = len(bodies) - len(kept)
    if loose:
        count = "1 loose piece" if loose == 1 else f"{loose} loose pieces"
        amount = _short(sum(m.volume for m in bodies) - sum(m.volume for m in kept))
        _warn(f"Left out {count} of {amount} {problem.domain.unit}³ that no load or support touches")
        mesh = trimesh.util.concatenate(kept)
    if len(kept) > 1:
        _warn(f"The part is in {len(kept)} separate pieces")
    return mesh


def export_part(problem, design, path, *, trim_to=None, threshold=0.5):
    """Save a design trimmed with the drawn part as .stl or .step, and return the mesh.

    Faces and holes of the part that the design reaches come out as drawn. The other
    surfaces show the cells of the grid, so a smaller pitch makes them finer. A grid from
    load_step, from_cad or load_stl trims to the part it was made from, and a Box to its
    faces. trim_to takes a closed mesh or an STL file in the coordinates of the problem, or
    a CAD solid or STEP file, which are converted to its unit. A problem loaded from a file
    needs it. It can be wider than the grid, which gives a design of one layer of cells its
    width. Loose pieces that no load or support touches are left out with a warning.

    A STEP file needs a part from load_step or from_cad, a box, or a CAD solid or STEP file
    in trim_to. Its remaining faces stay exact, such as the cylinder of a bolt hole. Every
    triangle of the new surface becomes one flat face, so a fine grid makes a large file.
    """
    from .research import _field

    rho = np.asarray(_field(problem, design), float)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
    kind = Path(path).suffix.lower()
    if kind not in (".stl", ".step", ".stp"):
        raise ValueError("Save a part as .stl or .step")
    full = problem.domain.inside & (rho >= threshold)
    if not full.any():
        raise ValueError("The design has no material at this threshold")
    solid = _cad_solid(problem.domain, trim_to) if kind != ".stl" else None
    shape = _shape(problem.domain, full, trim_to)
    rough = _contour(problem.domain, rho, threshold, shape)
    mesh = trimesh.boolean.intersection([rough, shape], engine="manifold")
    if mesh.is_empty:
        raise ValueError("Nothing of the design lies in the shape to trim to")
    mesh = _pieces(problem, mesh)
    if solid is not None:
        _write_step(problem.domain, solid, rough, mesh, path)
        return mesh
    data = mesh.export(file_type="stl")
    with Path(path).open("xb") as f:
        f.write(data)
    if not trimesh.load(BytesIO(data), file_type="stl").is_volume:
        _warn(
            "The saved file is open along a line, since the part touches itself there or lies far "
            "from the origin. summary and some other programs refuse it"
        )
    return mesh


def _cad_solid(domain, trim_to):
    """The CAD solid that a STEP file is cut from."""
    from .cad import box_solid, read_step

    if isinstance(trim_to, (str, Path)) and Path(trim_to).suffix.lower() in (".step", ".stp"):
        return read_step(trim_to)
    if trim_to is None and getattr(domain, "_solid", None) is not None:
        return domain._solid
    if trim_to is None and isinstance(domain, Box):
        return box_solid(domain.bounds, unit=domain.unit)
    if trim_to is None or isinstance(trim_to, (str, Path, trimesh.Trimesh)):
        raise ValueError("A STEP file needs a CAD part. Load the part from STEP, pass one as trim_to or save as .stl")
    return trim_to


def _write_step(domain, solid, rough, mesh, path):
    """Cut the CAD solid like the mesh and save the bodies that the mesh kept."""
    from .cad import _MM, cut_solid, read_solids, solid_volume, surface_mesh, write_step

    if len(rough.faces) > MOST_FACETS:
        raise ValueError(
            f"The surface has {len(rough.faces):,} triangles, and a STEP file would hold a face for each. "
            f"At most {MOST_FACETS:,} are allowed. Choose a larger pitch or save as .stl"
        )
    solids = cut_solid(solid, _surfaces(rough, made=True), unit=domain.unit)
    if len(solids) > 1:
        corners, near = cKDTree(mesh.vertices), domain.pitch / 50
        meshes = [surface_mesh(s, unit=domain.unit, tolerance=domain.pitch / 200) for s in solids]
        solids = [s for s, m in zip(solids, meshes) if (corners.query(m.vertices)[0] < near).mean() > 0.02]

    def whole(solids):
        # Facets of round faces make up for less than this.
        return abs(sum(map(solid_volume, solids)) / _MM[domain.unit] ** 3 / mesh.volume - 1) < 0.01

    if not whole(solids):
        raise ValueError("The CAD kernel lost a part of the design. Choose another pitch or save it as .stl")
    write_step(solids, path)
    if not whole(read_solids(path)):
        Path(path).unlink()
        raise ValueError("The design does not survive in a STEP file. Choose another pitch or save it as .stl")


# What it weighs and how far it gives --------------------------------------------------


def _responses(problem, cells, use_gpu, matrix_free):
    """What a design of full cells does in every load case, or in the only one."""
    out = {name: _response(problem, name, f, cells, use_gpu, matrix_free) for name, f in problem.cases.items()}
    if not problem._load_cases:
        return next(iter(out.values())) or {}
    # A case that the design does not carry stays empty.
    return {"cases": {name: found or {} for name, found in out.items()}}


def _bend(problem, forces, cells, use_gpu, matrix_free):
    """Forces with the own weight, their work, displacement of the nodes and solver, on full cells.

    Pieces that touch neither a support nor a force are left out, as in a saved part. None
    if the others do not carry the forces to a support. Cells with a common edge hold
    together here, for in the saved part the cells beside them often close the gap.
    """
    d = problem.domain
    labels, count = label(cells, TOUCHING)
    if count > 1:
        nodes, near = problem.fixed_dofs.any(-1) | forces.any(-1), np.zeros(cells.shape, bool)
        for corner in np.ndindex(2, 2, 2):
            near |= nodes[tuple(slice(i, i + n) for i, n in zip(corner, cells.shape))]
        cells = np.isin(labels, np.unique(labels[near & cells]))
        if not cells.any():
            return None
    weight = problem._own_weight(cells)
    acting = forces if forces[~problem.fixed_dofs].any() else weight
    _, _, ndof, F, free, fixed = _boundary(
        *d.dimensions, None, None, None, None, nodal_forces=acting, fixed_dofs=problem.fixed_dofs,
    )
    if not _connectivity(cells, _interfaces(d.shape, free, fixed, F, nodal_support=True), TOUCHING)["load_path"]:
        return None
    forces = forces + weight
    F = _boundary(
        *d.dimensions, None, None, None, None, nodal_forces=forces, fixed_dofs=problem.fixed_dofs,
    )[3]
    ev, name = _evaluator(
        d.shape, 1.0, np.zeros(d.shape, bool), None, ndof, F, free, use_gpu,
        **problem.material._elastic, pitch=d.pitch, matrix_free=matrix_free,
    )
    work = ev.evaluate(ev.xp.asarray(cells.astype(float)), 3.0)[0]
    return forces, cells, work, ev.displacement(), name


def _response(problem, case, forces, cells, use_gpu, matrix_free):
    """Mean displacement along the load, the largest one, the largest stress and their places."""
    d = problem.domain
    bent = _bend(problem, forces, cells, use_gpu, matrix_free)
    if bent is None:
        return None
    forces, cells, work, u, name = bent
    place = lambda node: (d.origin + np.array(node)[[1, 0, 2]] * d.pitch).tolist()
    size = np.linalg.norm(u, axis=-1) * incident_nodes(cells)
    at = np.unravel_index(size.argmax(), size.shape)
    out = dict(largest_displacement=float(size.max()), largest_displacement_at=place(at), solver=name)
    values = nodal_stress(u, cells, **problem.material._elastic, pitch=d.pitch)
    worst = largest_stress(values, _edges(problem, cells))
    if worst:
        out.update(largest_stress=worst[0], largest_stress_at=place(worst[1]))
        if problem.material.strength is not None:
            out["safety_factor"] = problem.material.strength / worst[0]
    # A mean along the load means something only if all forces point the same way.
    force = np.linalg.norm(forces.sum((0, 1, 2)))
    applied = problem._load_size(case) + np.linalg.norm(problem._own_weight(cells), axis=-1).sum()
    if force > (1 - 1e-6) * applied:
        out["deflection"] = float(work / force)
    return out


def _edges(problem, cells):
    """Nodes with a load or a support, next to which the stress can grow without end.

    A plane of symmetry holds all material of a layer in its own direction. It has no edge.
    """
    near, empty = problem._loaded, ~incident_nodes(cells)
    for c, axis in enumerate((1, 0, 2)):
        held = problem.fixed_dofs[..., c]
        plane = (held | empty).all(tuple({0, 1, 2} - {axis}), keepdims=True)
        near = near | (held & ~plane)
    return near


def stress(problem, design, *, case=None, use_gpu=False, matrix_free=None):
    """Von Mises stress at every node [y, x, z] of a design of full cells, zero without material.

    design is a Result or a density array and counts from a density of 0.5. With several
    load cases name one. The stress is in MPa for newtons and millimetres. Next to an edge
    of a support or a load it grows without end on finer grids, so read it further away.
    """
    from .research import _field

    problem.validate()
    forces = problem.cases[problem._case_name(case)]
    cells = np.asarray(_field(problem, design)) >= 0.5
    bent = _bend(problem, forces, cells, use_gpu, matrix_free)
    if bent is None:
        raise ValueError("The design does not carry the load to a support")
    _, cells, _, u, _ = bent
    return nodal_stress(u, cells, **problem.material._elastic, pitch=problem.domain.pitch)


def _short(x):
    """Three digits, without an exponent where that stays readable."""
    if x == 0:
        return "0"
    digits = 2 - int(np.floor(np.log10(abs(x))))
    return f"{x:,.{max(digits, 0)}f}" if digits < 7 else f"{x:.3g}"


class Summary(dict):
    """Volume, weight and displacement of a design, next to the part it was made from."""

    def __str__(self):
        unit, new, old = self["unit"], self["design"], self.get("original")
        columns = [("original", old)] * bool(old) + [("this design", new)]
        rows = [
            ("volume", "cm³", "volume_cm3"),
            ("weight", "g", "weight_g"),
            ("deflection under load", unit, "deflection"),
            ("largest displacement", unit, "largest_displacement"),
            ("largest stress", self["stress_unit"], "largest_stress"),
            ("safety factor", "", "safety_factor"),
        ]
        blocks = [("", lambda c: c)]
        blocks += [(name, lambda c, name=name: c.get("cases", {}).get(name, {})) for name in new.get("cases", {})]
        table = [("", [name for name, _ in columns])]
        for name, part in blocks:
            if name:
                table += [("", []), (name, [])]
            for what, of, key in rows:
                values = [part(c).get(key) for _, c in columns]
                if any(v is not None for v in values):
                    table.append((what, ["-" if v is None else f"{_short(v)} {of}".strip() for v in values]))
        first = max(22, *(len(name) + 2 for name, _ in blocks))
        wide = max(14, *(len(v) + 2 for _, values in table for v in values))
        lines = [(f"{what:<{first}}" + "".join(f"{v:>{wide}}" for v in values)).rstrip() for what, values in table]
        return "\n".join([self["title"], "", *lines, "", *self["notes"]])


def summary(problem, design, *, g_per_cm3=None, use_gpu=False, matrix_free=None):
    """Weigh a design and bend it under the load of a problem, next to the original part.

    design is an STL in the coordinates of the problem, a Result or a density array. The
    last two count the cells at a density of at least 0.5. g_per_cm3 is the weight of the
    material, for example 2.7 for aluminum and 1.24 for PLA. Without it Material.density
    counts. The original part is known for grids from load_step, from_cad and load_stl.

    The stress is the von Mises stress in MPa if forces are in newtons and lengths in
    millimetres. With Material.strength the summary adds the safety factor of the design,
    the strength divided by its largest stress. Print the result, or read it as a dict.
    """
    from .research import _field

    problem.validate()
    d, notes, mesh = problem.domain, [], None
    g_per_cm3 = problem.material.density if g_per_cm3 is None else g_per_cm3
    if g_per_cm3 is not None and not (np.isscalar(g_per_cm3) and 0 < g_per_cm3 < np.inf):
        raise ValueError("g_per_cm3 must be a positive number")
    cm3 = {"mm": 1e-3, "cm": 1.0, "m": 1e6}[d.unit]

    def column(volume, cells):
        out = {}
        if volume is not None:
            out["volume_cm3"] = float(volume * cm3)
            if g_per_cm3 is not None:
                out["weight_g"] = out["volume_cm3"] * float(g_per_cm3)
        if cells is not None:
            out.update(_responses(problem, cells, use_gpu, matrix_free))
        return out

    part = d.part
    if part is not None and part.is_volume:
        part = _joined(part)[0]
    if isinstance(design, (str, Path)):
        if Path(design).suffix.lower() in (".step", ".stp"):
            raise ValueError("summary does not read STEP. Pass the result, or save the design as .stl as well")
        mesh = drop_collapsed(trimesh.load_mesh(design))
        if not mesh.is_volume:
            raise ValueError("Expected a closed STL. Repair it, or pass the density to weigh its cells")
        mesh, pieces = _joined(mesh)
        volume = mesh.volume
        size = " × ".join(f"{s:.4g}" for s in mesh.extents)
        count = "one closed piece" if pieces == 1 else f"{pieces} separate pieces"
        title = f"{Path(design).name}: {count}, {size} {d.unit}"
        low, high = (mesh.bounds - d.bounds) / d.pitch
        slack = 1e-3 + np.spacing(np.abs(mesh.bounds).astype(np.float32)).max(0) / d.pitch
        cells = None
        if (low > -slack).all() and (high < slack).all():
            # Rounding must not decide about a centre on a face, so the cells of the grid count
            # there. _contour keeps the other surfaces 0.001 cells away from a centre outside.
            least, most = _least_and_most(mesh, d, NEAR / 40)
            cells = least | most & d.inside
            if part is not None and part.is_volume:
                # The facets of round drawn faces can lie further from a centre.
                _, most = _least_and_most(mesh, d)
                least, wide = _least_and_most(part, d)
                cells |= most & wide & ~least & d.inside
        else:
            notes.append(
                "The file reaches beyond the grid. Pass a problem of its size to see the deflection."
            )
    else:
        cells = np.asarray(_field(problem, design)) >= 0.5
        volume, title = cells.sum() * d.pitch**3, "Cells at a density of at least 0.5"

    out = Summary(title=title, unit=d.unit, notes=notes, design=column(volume, cells))
    out["stress_unit"] = "MPa" if d.unit == "mm" else f"per {d.unit}²"
    if mesh is not None:
        out["pieces"] = pieces
    if part is not None:
        out["original"] = column(part.volume if part.is_volume else None, d.inside)
        for found in (out["original"], *out["original"].get("cases", {}).values()):
            found.pop("safety_factor", None)  # the design alone has one
        if not part.is_volume:
            notes.append("The surface of the original part has gaps, so its volume is unknown.")
        elif mesh is not None:
            rest = trimesh.boolean.difference([mesh, part], engine="manifold")
            beyond = 0.0 if rest.is_empty else max(float(rest.volume), 0.0)
            out["outside_original_cm3"] = beyond * cm3
            if beyond > 1e-6 * part.volume:
                notes.append(
                    f"{_short(beyond * cm3)} cm³ lies outside the original part. "
                    "Some of its holes or faces have changed."
                )
            else:
                notes.append(
                    "No material lies outside the original part, so every hole is open to its "
                    "drawn size."
                )
    if cells is not None:
        kept = np.count_nonzero(problem.solid_mask)
        missing = np.count_nonzero(problem.solid_mask & ~cells)
        out["missing_kept_cells"] = int(missing)
        if missing:
            notes.append(f"{missing:,} of the {kept:,} cells to keep are empty.")
        cases = out["design"].get("cases", {"": out["design"]})
        lost = [name for name, found in cases.items() if "largest_displacement" not in found]
        if len(lost) < len(cases):
            stresses = [(c["largest_stress"], n, c["largest_stress_at"]) for n, c in cases.items() if "largest_stress" in c]
            seen = bool(stresses)
            notes.append(
                f"Displacements{' and stresses' * seen} come from the {d.pitch:g} {d.unit} grid. The stress leaves out what "
                f"lies within {CLEAR} cells of a support or a load{'' if seen else ', which is all of this design'}."
            )
            if seen:
                _, name, at = max(stresses)
                notes.append(
                    f"The largest stress{f', in case {name},' if name else ''} is at "
                    f"({', '.join(f'{v:.4g}' for v in at)}) {d.unit}. At a sharp inner corner it grows with every finer grid."
                )
        if label(cells)[1] > label(cells, TOUCHING)[1]:
            notes.append(
                "In places its cells touch only along an edge, where a grid says little. Save the part and "
                "repeat the summary of the file with half the pitch."
            )
        if lost:
            what = f"the load of {', '.join(lost)}" if lost[0] else "the load"
            notes.append(f"The design does not carry {what} to a support.")
    return out
