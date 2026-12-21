"""Geometric checks for the two README parts, using raw STL triangles in mm."""

import numpy as np
import trimesh
from scipy.spatial import cKDTree

EPS = 0.001  # Ignore contact at the seating plane, allow no radial contact.


def _clip(triangles, axis, level, sign):
    """Clip to sign * (coordinate - level) >= 0. Split surviving quads."""

    def intersection(a, end):
        fraction = (level - a[:, axis]) / (end[:, axis] - a[:, axis])
        return a + (end - a) * fraction[:, None]

    inside = (triangles[:, :, axis] - level) * sign >= 0
    count = inside.sum(axis=1)
    out = [triangles[count == 3]]
    for n in (1, 2):
        rows = np.flatnonzero(count == n)
        if not rows.size:
            continue
        # A is the lone vertex on one side, B and C are on the other.
        j = (inside[rows] == (n == 1)).argmax(axis=1)
        a = triangles[rows, j]
        b = triangles[rows, (j + 1) % 3]
        c = triangles[rows, (j + 2) % 3]

        p, q = intersection(a, b), intersection(a, c)
        if n == 1:
            out.append(np.stack([a, p, q], axis=1))
        else:
            out.extend([np.stack([b, c, p], axis=1), np.stack([c, p, q], axis=1)])
    return np.concatenate(out)


def _contains_origin(xy, tolerance):
    """2D point-in-triangle test for either winding, excluding zero-area faces."""
    nxt = np.roll(xy, -1, axis=1)
    cross = xy[:, :, 0] * nxt[:, :, 1] - xy[:, :, 1] * nxt[:, :, 0]
    same_sign = (cross.min(axis=1) >= -tolerance) | (cross.max(axis=1) <= tolerance)
    return same_sign & (np.abs(cross.sum(axis=1)) > 1e-9)


def _radius(triangles):
    """Minimum distance to the z axis over triangle interiors and edges."""
    if not len(triangles):
        return np.inf
    p = triangles[:, :, :2]
    if _contains_origin(p, 1e-10).any():
        return 0.0
    edge = np.roll(p, -1, axis=1) - p
    t = -(p * edge).sum(axis=2) / np.maximum((edge * edge).sum(axis=2), 1e-28)
    closest = p + edge * np.clip(t, 0, 1)[:, :, None]
    return np.sqrt(np.min((closest * closest).sum(axis=2)))


def _clearance(triangles, path):
    """Clip to the tool's axial extent before testing the required radius."""
    axis = path["axis"]
    a, b = path["a"] + EPS, path["b"] - EPS
    order = [i for i in range(3) if i != axis] + [axis]
    slab = _clip(_clip(triangles, axis, a, 1), axis, b, -1)[:, :, order]
    slab[:, :, :2] -= path["xy"]
    ray = path["ray"]
    if ray is None:
        return _radius(slab)
    # The mount eye moves down from above. For facets above the pivot,
    # the closest position along its insertion ray is at the facet's height.
    above = _clip(slab, ray, 0, 1)
    above[:, :, ray] = 0
    return min(_radius(above), _radius(_clip(slab, ray, 0, -1)))


def _rod_slack(triangles, path, pivot):
    """Conservative support-plane test on each half of the rod's swept slab."""
    x, z = pivot
    radius = path["diameter"] / 2
    angle = np.deg2rad(path["angle_deg"][1])
    slab = _clip(_clip(triangles, 1, -radius, 1), 1, radius, -1)
    slab = _clip(slab, 0, x, -1)  # The eye probe covers the rounded end.
    clearance = np.inf
    for sign in (-1, 1):
        half = _clip(slab, 2, z, sign)
        if half.size:
            d = sign * (half[:, :, 2] - z) * np.cos(angle) - (
                x - half[:, :, 0]
            ) * np.sin(angle)
            clearance = min(clearance, d.min())
    return clearance - radius


def _coverage(triangles, seat):
    """Fraction of annulus samples covered by planar bearing triangles."""
    axis = seat["axis"]
    flat = np.max(np.abs(triangles[:, :, axis] - seat["plane"]), axis=1) < EPS
    points = np.delete(triangles[flat], axis, axis=2) - seat["xy"]
    if not len(points):
        return 0.0
    angle = np.arange(720) * np.pi / 360
    radii = np.linspace(*seat["band"], 17)
    samples = (radii[:, None, None] * np.c_[np.cos(angle), np.sin(angle)]).reshape(
        -1, 2
    )
    centres = points.mean(axis=1)
    radius = np.linalg.norm(points - centres[:, None], axis=2).max(axis=1)
    nearby = cKDTree(samples).query_ball_point(centres, radius + EPS)
    indices = np.concatenate(nearby).astype(int)
    local = np.repeat(points, list(map(len, nearby)), axis=0) - samples[indices, None]
    hits = _contains_origin(local, 1e-7)
    return len(np.unique(indices[hits])) / len(samples)


def inspect(stl, case):
    """Recompute measurements from the exported mesh and the reference probe dimensions."""
    mesh = trimesh.load_mesh(stl, process=False)
    mesh.merge_vertices()
    if not mesh.is_volume:
        raise ValueError(
            "Expected a closed, consistently oriented STL with positive volume"
        )
    triangles = mesh.triangles
    paths, seats = [], []
    for p in case["paths"]:
        if p["kind"] == "rod sweep":
            pivot = next(q["xy"] for q in case["paths"] if q["kind"] == "pin")
            margin = _rod_slack(triangles, p, pivot)
        else:
            margin = _clearance(triangles, p) - p["diameter"] / 2
        paths.append(
            {
                "tag": p["tag"],
                "kind": p["kind"],
                "pass": bool(margin > EPS),
                "margin_mm": float(margin) if np.isfinite(margin) else None,
            }
        )
    for s in case["seats"]:
        fraction = _coverage(triangles, s)
        seats.append({"tag": s["tag"], "coverage": fraction, "pass": fraction == 1.0})
    return {"paths": paths, "seats": seats}
