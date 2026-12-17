"""Face connectivity and support contact on the original H8 grid."""

import numpy as np
from scipy import ndimage

from pytopo3d.utils.assembly import incident_nodes


def _interfaces(shape, free, fixed, force):
    """Only loads doing work count. A supported cell must touch a whole fixed face."""
    nodes = tuple(n + 1 for n in shape)
    loaded = np.zeros(force.size // 3, dtype=bool)
    loaded[free[force[free] != 0] // 3] = True
    fixed_nodes = np.zeros_like(loaded)
    fixed_nodes[fixed // 3] = True
    fixed_nodes = fixed_nodes.reshape(nodes, order="F")
    patches, count = ndimage.label(fixed_nodes)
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
    return loaded.reshape(nodes, order="F"), fixed_nodes, faces, count


def _connectivity(cells, interfaces):
    loaded, fixed, faces, patch_count = interfaces
    labels, count = ndimage.label(cells)  # six neighbours, no edges or corners
    sizes = np.bincount(labels.ravel())[1:]
    anchored = np.zeros(count + 1, dtype=bool)
    contacted = np.zeros(patch_count + 1, dtype=bool)
    for face in faces:
        touch = (face > 0) & cells
        anchored[labels[touch]] = True
        contacted[face[touch]] = True
    nodes = incident_nodes(cells)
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
