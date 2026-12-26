"""Face connectivity and support contact on the original H8 grid."""

from itertools import product

import numpy as np
from scipy import ndimage

from pytopo3d.utils.assembly import incident_nodes


def restrains_rigid_motion(constraints):
    """Check that homogeneous nodal restraints eliminate all six rigid motions.

    Each row of constraints is (y, x, z, component). For a restraint along
    axis n, rigid motion t + w cross r must satisfy n.t + (r cross n).w = 0.
    """
    if len(constraints) < 6:
        return False
    points = constraints[:, [1, 0, 2]].astype(float)
    points -= points.mean(axis=0)
    axes = np.eye(3)[constraints[:, 3]]
    return np.linalg.matrix_rank(np.column_stack((axes, np.cross(points, axes)))) == 6


def _interfaces(shape, free, fixed, force, *, nodal_support=False):
    """Only loads doing work count. Explicit DOFs can model rollers and point supports."""
    nodes = tuple(n + 1 for n in shape)
    loaded = np.zeros(force.size // 3, dtype=bool)
    loaded[free[force[free] != 0] // 3] = True
    fixed_nodes = np.zeros_like(loaded)
    fixed_nodes[fixed // 3] = True
    fixed_nodes = fixed_nodes.reshape(nodes, order="F")
    patches, count = ndimage.label(fixed_nodes)
    if nodal_support:
        coords = np.unravel_index(fixed // 3, nodes, order="F")
        constraints = np.column_stack((*coords, fixed % 3))
        return loaded.reshape(nodes, order="F"), fixed_nodes, patches, count, constraints
    faces = []
    for axis in range(3):
        # A square exists at a node if all four corners are fixed.
        face = patches
        for d in range(3):
            if d != axis:
                left, right = [slice(None)] * 3, [slice(None)] * 3
                left[d], right[d] = slice(None, -1), slice(1, None)
                face = np.minimum(face[tuple(left)], face[tuple(right)])
        for start in (0, 1):
            selection = [slice(None)] * 3
            selection[axis] = slice(start, shape[axis] + start)
            faces.append(face[tuple(selection)])
    return loaded.reshape(nodes, order="F"), fixed_nodes, faces, count, None


def _nodal_anchors(labels, constraints, anchored):
    """Check restraints incident on each face-connected body separately."""
    # A shared edge or corner cannot transmit another body's restraints.
    # Work at constrained nodes only, avoiding a grid scan per component.
    padded = np.pad(labels, 1)
    y, x, z = constraints[:, :3].T
    neighbors = np.stack([
        padded[y + dy, x + dx, z + dz] for dy, dx, dz in product(range(2), repeat=3)
    ])
    for component in np.unique(neighbors):
        if component:
            touches = (neighbors == component).any(axis=0)
            anchored[component] = restrains_rigid_motion(constraints[touches])


def _connectivity(cells, interfaces, structure=None):
    loaded, fixed, patches, patch_count, constraints = interfaces
    labels, count = ndimage.label(cells, structure)  # six neighbours unless told, no edges or corners
    sizes = np.bincount(labels.ravel())[1:]
    anchored = np.zeros(count + 1, dtype=bool)
    contacted = np.zeros(patch_count + 1, dtype=bool)
    nodes = incident_nodes(cells)
    if constraints is None:
        # Historical cell supports and default clamp require a whole fixed face.
        for face in patches:
            touch = (face > 0) & cells
            anchored[labels[touch]] = True
            contacted[face[touch]] = True
    else:
        contacted[patches[nodes & fixed]] = True
        _nodal_anchors(labels, constraints, anchored)
    reachable = incident_nodes(anchored[labels])
    return dict(
        components=int(count),
        component_cells=sorted(sizes.tolist(), reverse=True),
        detached_cells=int(sizes.sum() - sizes.max(initial=0)),
        unanchored_cells=int(sizes[~anchored[1:]].sum()),
        missing_load_nodes=int((loaded & ~nodes).sum()),
        missing_fixed_nodes=int((fixed & ~nodes).sum()),
        lost_support_patches=int(patch_count - contacted.sum()),
        load_path=bool(reachable[loaded].all()),
    )
