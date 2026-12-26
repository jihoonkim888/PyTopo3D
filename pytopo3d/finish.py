"""Save a design as a part, and tell what it weighs and how far it gives.

The density is carried past the edge of the grid, contoured once and trimmed once with
the drawn shape. Every face and hole that the design reaches is then the drawn one.
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .core.connectivity import _connectivity, _interfaces
from .core.optimizer import _boundary, _evaluator, _warn
from .geometry import Box
from .utils.assembly import incident_nodes
from .utils.later import Later
from .utils.stl_sampling import drop_collapsed, occupied

trimesh = Later("trimesh")
MARGIN = 2  # cells around the shape, so that no edge of the contour is left on it
MOST_CELLS = 2e8  # of the enlarged grid, which then takes about 6 GB
NEAR = 0.01  # cells. Rounding and the facets of round faces reach this far from a surface


# The part -----------------------------------------------------------------------------


def _bodies(mesh, made=False):
    """The separate bodies of a closed mesh, smallest first, each with its own cavities.

    made says that a Boolean of this module made the mesh. Its inner shells are cavities, while
    those of a file can also be bodies that are inside out.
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
    return [trimesh.util.concatenate(b) if len(b) > 1 else b[0] for b in bodies]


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
    acting = problem.fixed_dofs.any(-1) | problem.nodal_forces.any(-1)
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
    """Save a design as an STL trimmed with the drawn part, and return the mesh.

    Faces and holes of the part that the design reaches come out as drawn. The other
    surfaces show the cells of the grid, so a smaller pitch makes them finer. A grid from
    load_step, from_cad or load_stl trims to the part it was made from, and a Box to its
    faces. trim_to takes a closed mesh or an STL file in the coordinates of the problem, or
    a CAD solid or STEP file, which are converted to its unit. A problem loaded from a file
    needs it. It can be wider than the grid, which gives a design of one layer of cells its
    width. Loose pieces that no load or support touches are left out with a warning.
    """
    from .research import _field

    rho = np.asarray(_field(problem, design), float)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
    if Path(path).suffix.lower() != ".stl":
        raise ValueError("Save a part as .stl")
    full = problem.domain.inside & (rho >= threshold)
    if not full.any():
        raise ValueError("The design has no material at this threshold")
    shape = _shape(problem.domain, full, trim_to)
    rough = _contour(problem.domain, rho, threshold, shape)
    mesh = trimesh.boolean.intersection([rough, shape], engine="manifold")
    if mesh.is_empty:
        raise ValueError("Nothing of the design lies in the shape to trim to")
    mesh = _pieces(problem, mesh)
    data = mesh.export(file_type="stl")
    with Path(path).open("xb") as f:
        f.write(data)
    if not trimesh.load(BytesIO(data), file_type="stl").is_volume:
        _warn(
            "The saved file is open along a line, since the part touches itself there or lies far "
            "from the origin. summary and some other programs refuse it"
        )
    return mesh


# What it weighs and how far it gives --------------------------------------------------


def _response(problem, cells, use_gpu, matrix_free):
    """Mean movement along the load, the largest movement and its place, on full cells.

    None if the cells do not carry the load to a support.
    """
    d = problem.domain
    _, _, ndof, F, free, fixed = _boundary(
        *d.dimensions, None, None, None, None,
        nodal_forces=problem.nodal_forces, fixed_dofs=problem.fixed_dofs,
    )
    if not _connectivity(cells, _interfaces(d.shape, free, fixed, F, nodal_support=True))["load_path"]:
        return None
    ev, name = _evaluator(
        d.shape, 1.0, np.zeros(d.shape, bool), None, ndof, F, free, use_gpu,
        young_modulus=problem.material.young_modulus,
        poisson_ratio=problem.material.poisson_ratio,
        pitch=d.pitch, matrix_free=matrix_free,
    )
    solid = ev.xp.asarray(cells.astype(float))
    work = ev.evaluate(solid, 3.0)[0]
    size = np.linalg.norm(ev.displacement(), axis=-1) * incident_nodes(cells)
    at = np.unravel_index(size.argmax(), size.shape)
    out = dict(
        largest_movement=float(size.max()),
        largest_movement_at=(d.origin + np.array(at)[[1, 0, 2]] * d.pitch).tolist(),
        solver=name,
    )
    # A mean along the load means something only if all forces point the same way.
    total = np.linalg.norm(problem.nodal_forces.sum((0, 1, 2)))
    if total > (1 - 1e-6) * np.linalg.norm(problem.nodal_forces, axis=-1).sum():
        out["sag"] = float(work / total)
    return out


def _short(x):
    """Three digits, without an exponent where that stays readable."""
    if x == 0:
        return "0"
    digits = 2 - int(np.floor(np.log10(abs(x))))
    return f"{x:,.{max(digits, 0)}f}" if digits < 7 else f"{x:.3g}"


class Summary(dict):
    """Volume, weight and movement of a design, next to the part it was made from."""

    def __str__(self):
        unit, new, old = self["unit"], self["design"], self.get("original")
        columns = [("original", old)] * bool(old) + [("this design", new)]
        rows = [
            ("volume", "cm³", "volume_cm3"),
            ("weight", "g", "weight_g"),
            ("sag along the load", unit, "sag"),
            ("largest movement", unit, "largest_movement"),
        ]
        lines = [self["title"], "", " " * 20 + "".join(f"{name:>14}" for name, _ in columns)]
        for label, of, key in rows:
            if any(key in c for _, c in columns):
                values = [f"{_short(c[key])} {of}" if key in c else "-" for _, c in columns]
                lines.append(f"{label:<20}" + "".join(f"{v:>14}" for v in values))
        return "\n".join([*lines, "", *self["notes"]])


def summary(problem, design, *, g_per_cm3=None, use_gpu=False, matrix_free=None):
    """Weigh a design and bend it under the load of a problem, next to the original part.

    design is an STL in the coordinates of the problem, a Result or a density array. The
    last two count the cells at a density of at least 0.5. g_per_cm3 is the weight of the
    material, for example 2.7 for aluminum and 1.24 for PLA. The original part is known for
    grids from load_step, from_cad and load_stl. Print the result, or read it as a dict.
    """
    from .research import _field

    problem.validate()
    d, notes, mesh = problem.domain, [], None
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
            out.update(_response(problem, cells, use_gpu, matrix_free) or {})
        return out

    part = d.part
    if part is not None and part.is_volume:
        part = _joined(part)[0]
    if isinstance(design, (str, Path)):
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
                "The file reaches beyond the grid. Pass a problem of its size to see the sag."
            )
    else:
        cells = np.asarray(_field(problem, design)) >= 0.5
        volume, title = cells.sum() * d.pitch**3, "Cells at a density of at least 0.5"

    out = Summary(title=title, unit=d.unit, notes=notes, design=column(volume, cells))
    if mesh is not None:
        out["pieces"] = pieces
    if part is not None:
        out["original"] = column(part.volume if part.is_volume else None, d.inside)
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
        if "largest_movement" in out["design"]:
            notes.append(f"Movements come from the {d.pitch:g} {d.unit} grid. Strength is not checked.")
        else:
            notes.append("The design does not carry the load to a support.")
    return out
