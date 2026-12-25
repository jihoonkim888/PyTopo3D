"""Save a design as a part, and tell what it weighs and how far it gives.

The density is carried past the edge of the grid, contoured once and trimmed once with
the drawn shape. Every face and hole that the design reaches is then the drawn one.
"""

import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .core.connectivity import _connectivity, _interfaces
from .core.optimizer import _boundary, _evaluator
from .utils.assembly import incident_nodes
from .utils.later import Later
from .utils.stl_sampling import drop_collapsed, occupied

trimesh = Later("trimesh")
MARGIN = 2  # cells around the shape, so that no edge of the contour is left on it
MOST_CELLS = 2e8  # of the enlarged grid, which then takes about 6 GB


# The part -----------------------------------------------------------------------------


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
    return shape


def _shape(domain, trim_to):
    """What the design is trimmed with."""
    if trim_to is None:
        if domain.part is not None:
            if not domain.part.is_volume:
                raise ValueError(
                    "The surface of the CAD part has gaps. Save it as STL in a CAD program "
                    "and pass the file as trim_to"
                )
            return domain.part
        if domain.inside.all():
            return trimesh.creation.box(bounds=domain.bounds)
        raise ValueError("This grid does not know the part it was made from. Pass it as trim_to")
    shape = _closed(trim_to, domain)
    # Another unit or another place shows in the cells. The shape may cut into the grid and
    # reach beyond it, but between the two it must not hold cells that the grid leaves out.
    cells, sure = _cells(shape, domain)
    share = np.count_nonzero(cells & domain.inside) / np.count_nonzero(domain.inside)
    if share < 0.5:
        raise ValueError(
            f"trim_to covers {100 * share:.0f}% of the cells of the grid. Check its place and unit"
        )
    extra = np.count_nonzero(cells & sure & ~domain.inside)
    if extra:
        raise ValueError(
            f"trim_to holds {extra} cells that the grid leaves out. "
            "Pass the shape that the grid was made from"
        )
    return shape


def _cells(mesh, domain):
    """Cells whose centre lies in a mesh, and those whose centre does not lie on its surface."""
    triangles = (mesh.triangles - domain.origin) / domain.pitch
    one, other = (occupied(triangles, domain.dimensions, side) for side in (1, -1))
    return one | other, one == other


def _carry(domain, density, threshold, shape):
    """The density on a larger grid, and the number of cells added in front.

    A cell outside the part takes the density of the nearest cell of the part. Of several at
    the same distance one with material comes first, so that full faces stay full.
    """
    low, high = (shape.bounds - domain.origin) / domain.pitch
    before = np.maximum(MARGIN - np.floor(low + 1e-6), MARGIN).astype(int)
    after = np.maximum(np.ceil(high - 1e-6) - domain.dimensions + MARGIN, MARGIN).astype(int)
    if np.prod(before + domain.dimensions + after, dtype=float) > MOST_CELLS:
        raise ValueError("trim_to is far larger than the grid. Check its unit")
    pads = [(before[i], after[i]) for i in (1, 0, 2)]
    rho, inside = np.pad(density, pads), np.pad(domain.inside, pads)
    full = inside & (rho > threshold)
    if not full.any():
        raise ValueError("The design has no material at this threshold")
    far, near = distance_transform_edt(~inside, return_indices=True)
    farther, there = distance_transform_edt(~full, return_indices=True)
    return rho[tuple(np.where(farther <= far + 1e-9, there, near))], before


def _contour(domain, density, threshold, shape):
    from skimage.measure import marching_cubes

    rho, before = _carry(domain, density, threshold, shape)
    field, level = np.pad(rho.swapaxes(0, 1), 1).astype(np.float32), np.float32(threshold)
    # A sample on the level leaves a crack, and one very close to it several points in one place.
    gap = np.float32(min(1e-3, threshold / 2))
    field[abs(field - level) < gap] = level + gap
    vertices, faces, *_ = marching_cubes(field, level, gradient_direction="ascent")
    vertices = (vertices.astype(float) - 0.5 - before) * domain.pitch + domain.origin
    return trimesh.Trimesh(vertices, faces, process=False)


def _held(problem, piece):
    """Whether a load or a support acts on a piece, inside it or within a cell of its surface."""
    d = problem.domain
    acting = problem.fixed_dofs.any(-1) | problem.nodal_forces.any(-1)
    nodes = np.argwhere(acting)[:, [1, 0, 2]]
    low, high = (piece.bounds - d.origin) / d.pitch
    nodes = nodes[((nodes >= low - 1) & (nodes <= high + 1)).all(1)]
    if not len(nodes):
        return False
    near = cKDTree(d.origin + nodes * d.pitch)
    if near.query(piece.vertices)[0].min() <= d.pitch:
        return True
    # A flat face can be larger than a cell without a vertex in it.
    points, _ = trimesh.remesh.subdivide_to_size(piece.vertices, piece.faces, d.pitch, max_iter=60)
    if near.query(points)[0].min() <= d.pitch:
        return True
    return bool((incident_nodes(_cells(piece, d)[0]) & acting).any())


def _surrounds(mesh, point):
    """Whether a point lies in a closed surface, by the solid angles of its triangles."""
    a, b, c = np.moveaxis(mesh.triangles - point, 1, 0)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    ab, bc, ca = ((v * w).sum(1) for v, w in ((a, b), (b, c), (c, a)))
    turns = np.arctan2((a * np.cross(b, c)).sum(1), la * lb * lc + ab * lc + bc * la + ca * lb)
    return abs(turns.sum()) > np.pi  # 2 pi inside and 0 outside


def _pieces(problem, mesh):
    """Leave out loose pieces that no load or support touches, and report the others."""
    shells = mesh.split(only_watertight=False, repair=False)
    solids = sorted((m for m in shells if m.volume > 0), key=lambda m: -m.volume)
    if len(solids) < 2:
        return mesh
    loose = [m for m in solids if not _held(problem, m)]
    if len(loose) == len(solids):
        del loose[0]  # keep the largest
    left = len(solids) - len(loose)
    if loose:
        count = "1 loose piece" if len(loose) == 1 else f"{len(loose)} loose pieces"
        amount = _short(sum(m.volume for m in loose))
        warnings.warn(
            f"Left out {count} of {amount} {problem.domain.unit}³ that no load or support touches",
            stacklevel=4,
        )
        # The walls of a cavity go with the piece around it.
        gone = {id(m) for m in loose}
        mesh = trimesh.util.concatenate([
            m for m in shells
            if id(m) not in gone
            and not (m.volume < 0 and any(_surrounds(s, m.vertices[0]) for s in loose))
        ])
    if left > 1:
        warnings.warn(f"The part is in {left} separate pieces", stacklevel=4)
    return mesh


def export_part(problem, design, path, *, trim_to=None, threshold=0.5):
    """Save a design as an STL trimmed with the drawn part, and return the mesh.

    Faces and holes of the part that the design reaches come out as drawn. The other
    surfaces show the cells of the grid, so a smaller pitch makes them finer. A grid from
    load_step, from_cad or load_stl trims to the part it was made from, and a box to its
    faces. trim_to takes a closed mesh, a CAD solid or a STEP or STL file instead, in the
    coordinates of the problem. It can be wider than the grid, which gives a design of one
    layer of cells its width. Loose pieces that no load or support touches are left out
    with a warning.
    """
    from .research import _field

    rho = np.asarray(_field(problem, design), float)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
    if Path(path).suffix.lower() != ".stl":
        raise ValueError("Save a part as .stl")
    shape = _shape(problem.domain, trim_to)
    rough = _contour(problem.domain, rho, threshold, shape)
    mesh = trimesh.boolean.intersection([rough, shape], engine="manifold")
    if mesh.is_empty:
        raise ValueError("Nothing of the design lies in the shape to trim to")
    mesh = _pieces(problem, mesh)
    with Path(path).open("xb") as f:
        f.write(mesh.export(file_type="stl"))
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
            if new.get(key) is not None:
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
        out = dict(volume_cm3=float(volume * cm3))
        if g_per_cm3 is not None:
            out["weight_g"] = out["volume_cm3"] * float(g_per_cm3)
        if cells is not None:
            out.update(_response(problem, cells, use_gpu, matrix_free) or {})
        return out

    if isinstance(design, (str, Path)):
        mesh = drop_collapsed(trimesh.load_mesh(design))
        if not mesh.is_volume:
            raise ValueError("Expected a closed STL")
        shells = mesh.split(only_watertight=False, repair=False)
        volume, pieces = mesh.volume, sum(m.volume > 0 for m in shells)
        size = " × ".join(f"{s:.4g}" for s in mesh.extents)
        count = "one closed piece" if pieces == 1 else f"{pieces} separate pieces"
        title = f"{Path(design).name}: {count}, {size} {d.unit}"
        low, high = (mesh.bounds - d.bounds) / d.pitch
        cells = None
        if (low > -1e-3).all() and (high < 1e-3).all():
            cells, sure = _cells(mesh, d)
            cells &= sure | d.inside  # a centre on a drawn face counts as the grid counted it
        else:
            notes.append(
                "The file reaches beyond the grid. Pass a problem of its size to see the sag."
            )
    else:
        cells = np.asarray(_field(problem, design)) >= 0.5
        volume, title = cells.sum() * d.pitch**3, "Cells at a density of at least 0.5"

    out = Summary(title=title, unit=d.unit, notes=notes, design=column(volume, cells))
    if mesh is not None:
        out["pieces"] = int(pieces)
    if d.part is not None:
        out["original"] = column(d.part.volume, d.inside)
        if mesh is not None:
            rest = trimesh.boolean.difference([mesh, d.part], engine="manifold")
            beyond = 0.0 if rest.is_empty else max(float(rest.volume), 0.0)
            out["outside_original_cm3"] = beyond * cm3
            if beyond > 1e-6 * d.part.volume:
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
