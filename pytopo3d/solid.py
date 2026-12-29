"""A separate, checked solid candidate from a continuous design."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .core.connectivity import _connectivity, restrains_rigid_motion
from .core.feasibility import buildable, interfaces, one_body, pinches, preflight
from .core.printing import AXES, PrintFilter, extent, unsupported
from .utils.assembly import incident_nodes


@dataclass(frozen=True)
class SolidDesign:
    """The proposed binary field, or None when no candidate passed the checks."""

    density: np.ndarray | None
    report: dict


def _touching(nodes):
    """All cells with a corner on the selected nodes, in y,x,z order."""
    cells = np.zeros(np.subtract(nodes.shape, 1), bool)
    for offsets in np.ndindex(2, 2, 2):
        cells |= nodes[tuple(slice(i, i + n) for i, n in zip(offsets, cells.shape))]
    return cells


def _anchors(cells, available, contacts, rho):
    """Recover the missing loads and one contact per support patch.

    On point and roller supports, additional contacts may be needed to stop
    all six rigid motions. In that case retain the whole support footprint.
    """
    loads, fixed, patches, count, constraints = contacts
    missing = np.argwhere(loads & ~incident_nodes(cells))
    for node in missing:
        near = tuple(slice(max(0, i - 1), i + 1) for i in node)
        if not cells[near].any():
            local = np.where(available[near], rho[near], -np.inf)
            cells[near].flat[local.argmax()] = True
    hit = np.unique(patches[incident_nodes(cells)])
    for patch in np.setdiff1d(np.arange(1, count + 1), hit):
        allowed = _touching(patches == patch) & available
        cells.flat[np.argmax(np.where(allowed, rho, -np.inf))] = True
    touches = incident_nodes(cells)[tuple(constraints[:, :3].T)]
    if not restrains_rigid_motion(constraints[touches]):
        cells |= _touching(fixed) & available


def _join(cells, available, rho):
    """Grow face paths from the largest body, preferring high densities."""
    labels, count = ndimage.label(cells)
    if count <= 1:
        return
    from skimage.graph import MCP

    root = int(np.bincount(labels.ravel())[1:].argmax()) + 1
    start = tuple(np.argwhere(labels == root)[0])
    costs = np.where(available, np.where(cells, 0.0, (1 - rho) ** 2 + 1e-6), -1.0)
    graph = MCP(costs, fully_connected=False)
    distance, _ = graph.find_costs([start])
    ends = ndimage.minimum_position(distance, labels, np.arange(1, count + 1))
    for end in ends:
        if labels[end] != root:
            cells[tuple(np.array(graph.traceback(end)).T)] = True


def _repeat(problem, cells):
    for name in problem._mirrored:
        axis = AXES[name]
        region = extent(~problem.obstacle_mask, axis)
        cells[region] |= np.flip(cells[region], axis)
    if problem._extruded:
        axis = AXES[problem._extruded]
        region = extent(~problem.obstacle_mask, axis)
        cells[region] |= cells[region].any(axis=axis, keepdims=True)


def _support(problem, cells, available, rho):
    """Trace each unsupported voxel back to the bed through buildable cells."""
    rule = PrintFilter(problem._upward, problem.obstacle_mask, cells)
    layers, possible, scores = (rule._turn(x) for x in (cells, available, rho))
    for k in range(layers.shape[-1] - 1, rule.first, -1):
        below = layers[:, :, k - 1]
        need = layers[:, :, k] & ~ndimage.binary_dilation(below)
        for y, x in np.argwhere(need):
            choices = [(a, b) for a, b in ((y, x), (y-1, x), (y+1, x), (y, x-1), (y, x+1))
                       if 0 <= a < below.shape[0] and 0 <= b < below.shape[1] and possible[a, b, k - 1]]
            if choices:
                below[max(choices, key=lambda ij: (below[ij], scores[ij][k - 1]))] = True


def _candidate(problem, rho, available, contacts, order, n):
    cells = problem.solid_mask.copy()
    cells.flat[order[:n]] = True
    # Discard unneeded islands before spending the material budget on bridges.
    labels, count = ndimage.label(cells)
    if count > 1:
        needed = problem.solid_mask | _touching(contacts[0] | contacts[1])
        keep = np.unique(labels[needed & cells])
        if not keep.size:
            keep = [np.bincount(labels.ravel())[1:].argmax() + 1]
        cells = np.isin(labels, keep)
    _anchors(cells, available, contacts, rho)
    # Symmetry and printing can introduce another disconnected component.
    # Only accept a fixed point. A failed construction never changes the input.
    for _ in range(8):
        before = cells.sum()
        _join(cells, available, rho)
        # Fill a missing corner of each nonmanifold contact. All additions
        # count against the budget, just like bridges and print supports.
        for region in pinches(cells):
            local = cells[region]
            if local.sum() not in (2, 6) or not np.array_equal(local, np.flip(local)):
                continue
            choices = available[region] & ~local
            if not choices.any():
                return None
            local.flat[np.argmax(np.where(choices, rho[region], -np.inf))] = True
        _repeat(problem, cells)
        if (cells & ~available).any():
            return None
        if problem._upward:
            _support(problem, cells, available, rho)
        if cells.sum() == before:
            break
    else:
        return None
    check = _connectivity(cells, contacts)
    if check["components"] != 1 or check["lost_support_patches"] or not check["load_path"] or check["unanchored_cells"]:
        return None
    if problem._upward and unsupported(cells, problem._upward, problem.obstacle_mask).any():
        return None
    return cells


def solid_design(problem, design, *, threshold=0.5, displacement_margin=0., use_gpu=False, matrix_free=None):
    """Propose a separate, connected binary design and re-solve every case.

    Search nested sets of the densest free cells. Add paths and supporting
    material, trim to the volume budget and, if necessary, try larger sets.
    Limits can be nonmonotone. A failed search is not proof of infeasibility.
    A successful one covers only the grid. Check the exported surface separately.
    A margin of 0.1 asks for at most 90% of each built-in displacement cap.
    The original caps in the problem and in the report stay unchanged.
    """
    from .core.general import Model
    from .printing import printability
    from .research import OptimizationSettings, _field

    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
    if not np.isscalar(displacement_margin) or not 0 <= displacement_margin < 1:
        raise ValueError("displacement_margin must be in [0, 1)")
    if displacement_margin and not problem._limits:
        raise ValueError("displacement_margin requires a built-in displacement limit")
    screen = preflight(problem)
    rho = _field(problem, design).astype(float)
    original = rho >= threshold
    contacts = interfaces(problem)
    report = dict(
        problem_id=problem.fingerprint(), threshold=float(threshold), preflight=screen,
        displacement_margin=float(displacement_margin),
        original=_connectivity(original, contacts), attempts=[], status="no_candidate",
    )
    if screen["issues"]:
        report["status"] = "blocked_by_geometry"
        return SolidDesign(None, report)
    available = one_body(buildable(problem), contacts, problem.solid_mask)
    eligible = np.flatnonzero(available & ~problem.solid_mask)
    order = eligible[np.argsort(-rho.flat[eligible], kind="stable")]
    count = int(original.flat[eligible].sum())
    budget = int(np.floor(np.nextafter(problem.budget, np.inf)))
    high = min(len(order), budget - int(problem.solid_mask.sum()))
    low, n, best = 0, min(count, high), None
    model = None
    while low <= high:
        cells = _candidate(problem, rho, available, contacts, order, n)
        trial = dict(requested=n, cells=None if cells is None else int(cells.sum()))
        report["attempts"].append(trial)
        if cells is None or trial["cells"] > budget:
            trial["status"] = "geometry" if cells is None else "budget"
            high = n - 1
        elif problem._thickness and (
            thickness := printability(problem, cells, thickness=problem._thickness)
        )["thin_share"] > 0:
            trial.update(status="thickness", thin_share=thickness["thin_share"])
            low = n + 1
        else:
            if model is None:
                model = Model(problem, OptimizationSettings(rmin=1.0, use_gpu=use_gpu, matrix_free=matrix_free))
            goal, cases, limits, residual = model.report(cells.astype(float), 3.0)
            if problem.fingerprint() != report["problem_id"]:
                raise ValueError("Problem changed during solid design assessment")
            trial.update(limits=limits, residual=residual)
            # Model lists the volume first, then the built-in limits, then
            # callbacks. User-defined limits may have any name or units.
            first = int(problem.volume_fraction is not None)
            for li in limits[first:len(limits) - len(problem._own_limits)]:
                li["design_cap"] = (1. - displacement_margin) * li["at_most"]
            if not all(li["met"] and li["value"] <= li.get("design_cap", li["at_most"]) for li in limits):
                trial["status"] = "limits"
                low = n + 1
            else:
                trial["status"] = "passed"
                if best is None or abs(n - count) < abs(best[0] - count):
                    best = n, cells, goal, cases, limits, residual
                if n == count:
                    break
                if n < count:
                    low = n + 1
                else:
                    high = n - 1
        n = (low + high) // 2
    if best is None:
        return SolidDesign(None, report)
    _, cells, goal, cases, limits, residual = best
    report.update(
        status="grid_passed", connectivity=_connectivity(cells, contacts), solver=model.solver,
        added_cells=int((cells & ~original).sum()), removed_cells=int((original & ~cells).sum()),
        objective=goal, cases=cases, limits=limits, residual=residual,
        volume_fraction=float(cells.sum() / (~problem.obstacle_mask).sum()),
    )
    if problem._thickness:
        report["thickness"] = printability(problem, cells, thickness=problem._thickness)
    return SolidDesign(cells.astype(float), report)
