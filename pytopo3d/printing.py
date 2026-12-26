"""Tell what a 3D printer has to deal with in a finished design."""

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label
from scipy.ndimage import maximum as largest_of

from .core.printing import support_cells, unsupported
from .problem import SIDES
from .utils.assembly import incident_nodes

FINE, COARSE = 4, 2  # parts of a cell along each side when a thickness is measured
LARGE = 200_000  # cells from which the coarse parts have to do, to save memory


class PrintReport(dict):
    """Material in mid-air for each printing direction, closed hollows and thin places."""

    def __str__(self):
        lines = ["printed along   in mid-air   supports below"]
        for up, d in self["directions"].items():
            lines.append(f"{up:<13}{d['unsupported_cm2']:>10.4g} cm²{d['support_cm3']:>12.4g} cm³")
        count = self["hollows"]
        lines += ["", "No closed hollows." if not count else (
            f"{count} closed hollow{'s' * (count > 1)} of {self['hollow_cm3']:.4g} cm³ in all. Powder or resin would stay in there."
        )]
        if "thin_share" in self:
            lines.append(
                f"{self['thin_share']:.1%} of the material is thinner than {self['thickness']:g} {self['unit']}, "
                f"{self['thin_reserved_share']:.1%} in reserved cells."
            )
            if self["middle_planes"]:
                lines.append(
                    f"The part goes on beyond {' and '.join(self['middle_planes'])}, which is held like the middle of "
                    "a symmetric part."
                )
        return "\n".join(lines)


def printability(problem, design, *, thickness=None):
    """Look for material in mid-air, closed hollows and thin places in a design.

    design is a Result or a density array and counts from a density of 0.5. A cell hangs in
    mid-air if neither the cell below nor one of that cell's four neighbours is solid, so
    slopes up to 45 degrees need no support. The lowest cells stand on the plate. The six
    printing directions stand side by side. thickness in domain units also asks for the
    share of the material in branches and walls thinner than that, and how much of it are
    reserved cells. A side of the grid that is held only against leaving it counts as the
    middle of a symmetric part there. Print the report, or read it as a dict.
    """
    from .geometry import _positive
    from .research import _field

    d = problem.domain
    density = np.asarray(_field(problem, design), float)
    cells = density >= 0.5
    if not cells.any():
        raise ValueError("The design has no material at a density of 0.5")
    cm = {"mm": 0.1, "cm": 1.0, "m": 100.0}[d.unit] * d.pitch
    low, high = np.argwhere(cells).min(0), np.argwhere(cells).max(0) + 1
    body = cells[tuple(slice(a, b) for a, b in zip(low, high))]  # it stands on the plate, not on the grid
    directions = {
        up: {
            "unsupported_cm2": float(unsupported(body, up).sum() * cm**2),
            "support_cm3": float(support_cells(body, up).sum() * cm**3),
        }
        for up in SIDES
    }
    empty, _ = label(np.pad(~cells, 1, constant_values=True))
    closed = np.unique(empty[(empty > 0) & (empty != empty[0, 0, 0])])
    report = PrintReport(
        unit=d.unit, directions=directions, hollows=int(closed.size),
        hollow_cm3=float(np.isin(empty, closed).sum() * cm**3),
    )
    if thickness is not None:
        length = _positive(thickness, "thickness")
        # Three cells of 1.4 mm are as thick as 4.2 mm, whatever the rounding says.
        across = length / d.pitch * (1 - 1e-9)
        middle = _middle_planes(problem, cells)
        pads = [
            [min(int(across) + 2, n) if n > 1 and (axis, end) in middle else 0 for end in (0, -1)]
            for axis, n in enumerate(d.shape)
        ]
        thin, full = thin_parts(*(np.pad(a, pads, mode="symmetric") for a in (density, d.inside)), across)
        thin, full = (a[tuple(slice(p, p + n) for (p, _), n in zip(pads, d.shape))] for a in (thin, full))
        report.update(
            thickness=length, thin_share=float(thin.sum() / full.sum()),
            thin_reserved_share=float(thin[problem.solid_mask].sum() / full.sum()),
            middle_planes=list(middle.values()),
        )
    return report


def _middle_planes(problem, cells):
    """Sides of the grid that only keep a design from passing them, by storage axis and end.

    A model of one half ends like that. A wall holds a design in every direction.
    """
    d, nodes, found = problem.domain, incident_nodes(cells), {}
    for c, axis in enumerate((1, 0, 2)):
        for end in (0, -1):
            held = problem.fixed_dofs.take(end, axis)[nodes.take(end, axis)]
            if held.size and held[:, c].all() and not held.all():
                at = d.origin[c] + (d.shape[axis] * d.pitch if end else 0)
                found[axis, end] = f"{'xyz'[c]} = {at:g} {d.unit}"
    return found


def thin_parts(density, inside, diameter):
    """How much of every cell is thin, where no ball of this diameter in cells fits, and how much is full.

    The part is measured as it is saved, with its surface at a density of 0.5 between the
    cells. Plain edges and corners do not count. A ball leaves them out as well, but they end
    close to where it reaches, and they are never as deep as the middle of a thin wall.
    """
    m = FINE if density.size <= LARGE else COARSE
    drawn = not inside.all()
    if drawn:  # behind a drawn face the design goes on, and then the face cuts it off
        near = distance_transform_edt(~inside, return_distances=False, return_indices=True)
        density = density[tuple(near)]
    fine = _split(density, m, "edge") >= 0.5
    if drawn:
        fine &= _split(inside.astype(float), m, "constant") >= 0.5
    radius = diameter * m / 2
    body = np.pad(fine, 1)
    for axis, n in enumerate(density.shape):
        if n == 1:  # one layer of cells stands for a sheet of any width
            body = body.take([1] * (int(radius) + 3), axis)
    thin = _thin(body, radius, m)
    for axis, n in enumerate(density.shape):
        thin = thin.take([1] * (m + 2), axis) if n == 1 else thin
    shape = [k for n in density.shape for k in (n, m)]
    return [a.reshape(shape).mean((1, 3, 5)) for a in (thin[1:-1, 1:-1, 1:-1], fine)]


def _thin(body, radius, m):
    """Parts of cells in thin places. The radius of the ball is in parts, m of them to a cell."""
    depth = distance_transform_edt(body) - 0.5
    core = depth >= radius - 0.5
    if not core.any():
        return body
    reached = distance_transform_edt(~core) <= radius
    pieces, count = label(body & ~reached)
    if not count:
        return np.zeros_like(body)
    names = np.arange(1, count + 1)
    deep = largest_of(depth, pieces, names) > radius * (1 - 0.5**0.5) + 0.3 * m
    # A ball touches a corner up to sqrt(3) - 1 of its radius.
    away = distance_transform_edt(~reached)
    deep |= largest_of(away, pieces, names) > radius * (3**0.5 - 1) + 0.5 * m
    # A short neck is no deeper than an edge, but it joins two places that the balls reach.
    for i, box in enumerate(find_objects(pieces)):
        if not deep[i]:
            box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
            beside = binary_dilation(pieces[box] == i + 1) & reached[box]
            deep[i] = label(beside, np.ones((3, 3, 3)))[1] > 1
    return np.append(False, deep)[pieces]


def _split(field, m, beyond):
    """Values between the cells, at the centres of m parts of every cell along each axis.

    Past the edge of the grid comes more of the same with "edge" and nothing with "constant".
    """
    for axis, n in enumerate(field.shape):
        at = (np.arange(n * m) + 0.5) / m + 0.5
        low = at.astype(int)
        share = (at - low).reshape([-1 if a == axis else 1 for a in range(3)])
        wide = np.pad(field, [(int(a == axis),) * 2 for a in range(3)], mode=beyond)
        field = wide.take(low, axis) * (1 - share) + wide.take(low + 1, axis) * share
    return field
