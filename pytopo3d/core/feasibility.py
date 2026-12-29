"""Necessary geometric conditions for a single supported, printable body."""

import numpy as np
from scipy import ndimage

from .connectivity import _connectivity, _interfaces
from .printing import PrintFilter, _carriers


def interfaces(problem):
    """Union of all external load footprints, even for opposite and overlapping cases."""
    fixed = problem.fixed_dofs.transpose(2, 1, 0, 3).ravel()
    loaded = np.zeros_like(problem.fixed_dofs)
    for forces in problem.cases.values():
        loaded |= forces != 0
    return _interfaces(
        problem.domain.shape, np.flatnonzero(~fixed), np.flatnonzero(fixed),
        loaded.transpose(2, 1, 0, 3).ravel(), nodal_support=True,
    )


def buildable(problem):
    """Largest set reachable from the bed by the five allowed steps in each layer."""
    cells = ~problem.obstacle_mask
    if problem._upward:
        rule = PrintFilter(problem._upward, ~cells, cells)
        layers = rule._turn(cells)
        for k in range(rule.first + 1, layers.shape[2]):
            layers[:, :, k] &= _carriers(layers[:, :, k - 1]).any(axis=0)
    return cells


def pinches(cells):
    """Blocks where exposed cell faces meet only at an edge or a vertex.

    The four cells around an edge alternate inside and outside. Around a
    vertex the two occupied (or two empty) octants can lie opposite each
    other even when every edge is manifold. Neither pattern needs padding.
    """
    for axis in range(3):
        planes = np.moveaxis(cells, axis, 0)
        a, b = planes[:, :-1, :-1], planes[:, 1:, :-1]
        c, d = planes[:, :-1, 1:], planes[:, 1:, 1:]
        edge = (a == d) & (b == c) & (a != b)
        if edge.any():
            shape = [2] * 3
            shape[axis] = 1
            for idx in np.argwhere(np.moveaxis(edge, 0, axis)):
                yield tuple(slice(i, i + n) for i, n in zip(idx, shape))
    n, m, length = np.subtract(cells.shape, 1)
    corners = [cells[i:i+n, j:j+m, k:k+length] for i, j, k in np.ndindex(2, 2, 2)]
    opposite = np.logical_and.reduce([corners[i] == corners[7-i] for i in range(4)])
    vertex = opposite & np.isin(sum(c.astype(np.int8) for c in corners[:4]), [1, 3])
    for idx in np.argwhere(vertex):
        yield tuple(slice(i, i + 2) for i in idx)


def one_body(available, contacts, keep):
    """Select a component that can carry every interface and contain all kept cells."""
    labels, count = ndimage.label(available)
    if not count:
        return None
    if keep.any():
        ids = np.unique(labels[keep])
        if len(ids) != 1 or not ids[0]:
            return None
    else:
        # A possible component must touch this first fixed node patch.
        patch = contacts[2] == 1
        ids = np.unique(np.concatenate([
            labels[patch[tuple(slice(i, i + n) for i, n in zip(offset, labels.shape))]]
            for offset in np.ndindex(2, 2, 2)
        ]))
        sizes = np.bincount(labels.ravel())
        ids = sorted(ids[ids > 0], key=lambda i: -sizes[i])
    for i in ids:
        part = labels == i
        result = _connectivity(part, contacts)
        if result["load_path"] and not (result["unanchored_cells"] or result["lost_support_patches"]):
            return part
    return None


def preflight(problem):
    """Check necessary conditions before optimizing. No elasticity solve is run.

    The report assumes one face-connected body touching every support patch.
    An empty issue list does not establish feasibility of the numerical limits.
    """
    problem.validate()
    contacts = interfaces(problem)
    cells = buildable(problem)
    contact = _connectivity(cells, contacts)
    unsupported = int((problem.solid_mask & ~cells).sum())
    # A face path between retained cells must cross every empty layer
    # between them. A bridge can fill gaps on multiple axes at once.
    reserved = int(problem.solid_mask.sum())
    gaps = 0
    for axis in range(3):
        occupied = np.flatnonzero(np.moveaxis(problem.solid_mask, axis, 0).any(axis=(1, 2)))
        if occupied.size:
            gaps = max(gaps, int(occupied[-1] - occupied[0] + 1 - occupied.size))
    issues = []
    if unsupported:
        issues.append("unreachable_reserved_cells")
    if not contact["load_path"]:
        issues.append("no_load_path")
    if contact["lost_support_patches"]:
        issues.append("lost_support_patches")
    if one_body(cells, contacts, problem.solid_mask) is None:
        issues.append("no_common_body")
    if reserved + gaps > np.nextafter(problem.budget, np.inf):
        issues.append("insufficient_bridge_budget")
    return dict(
        issues=issues, build_direction=problem._upward, unreachable_reserved_cells=unsupported,
        available_cells=int((~problem.obstacle_mask).sum()), reachable_cells=int(cells.sum()),
        reserved_cells=reserved, minimum_bridge_cells=gaps, budget_cells=float(problem.budget),
        connectivity=contact,
    )
