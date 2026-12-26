"""World-space geometry with xyz coordinates and y-first array storage."""

import numpy as np

from .utils.assembly import incident_nodes


def _positive(value, name):
    if (
        not np.isscalar(value)
        or np.asarray(value).dtype.kind not in "iuf"
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _xyz(value, name):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain three finite coordinates")
    return a.astype(float)


def _frame(origin, pitch, unit):
    if unit not in ("mm", "cm", "m"):
        raise ValueError("Use mm, cm or m consistently for geometry and material")
    return tuple(_xyz(origin, "origin").tolist()), _positive(pitch, "pitch"), unit


class Surface:
    """Area contributions at XYZ grid nodes and adjacent material cells.

    A node can occur multiple times, for example along a shared edge. Weights
    are areas in the domain's squared length unit. They add up to a positive area.
    A node behind a curved or slanted face can have a negative one. Normals point outwards.
    """

    def __init__(self, nodes, weights, normals, cells, *, origin=(0, 0, 0), pitch=1.0, unit="mm"):
        self.origin, self.pitch, self.unit = _frame(origin, pitch, unit)
        self.nodes = np.array(nodes, copy=True)
        self.cells = np.array(cells, copy=True)
        self.weights = np.array(weights, dtype=float, copy=True)
        self.normals = np.array(normals, dtype=float, copy=True)
        if self.cells.ndim != 3 or self.cells.dtype != bool or not self.cells.any():
            raise ValueError("A surface needs adjacent cells")
        ny, nx, nz = self.cells.shape
        if (
            self.nodes.ndim != 2
            or self.nodes.shape[1] != 3
            or not self.nodes.size
            or self.nodes.dtype.kind not in "iu"
            or (self.nodes < 0).any()
            or (self.nodes > (nx, ny, nz)).any()
        ):
            raise ValueError("Invalid surface node indices")
        if not incident_nodes(self.cells)[tuple(self.nodes[:, [1, 0, 2]].T)].all():
            raise ValueError("Each surface node must touch an adjacent material cell")
        if (
            self.weights.shape != (len(self.nodes),)
            or not np.isfinite(self.weights).all()
            or not self.weights.all()
            or not 0 < self.weights.sum() < np.inf
        ):
            raise ValueError("Invalid surface areas")
        if self.normals.shape != self.nodes.shape or not np.allclose(
            np.linalg.norm(self.normals, axis=1), 1.0, rtol=1e-7
        ):
            raise ValueError("Surface normals must be unit vectors")
        for array in (self.nodes, self.cells, self.weights, self.normals):
            array.setflags(write=False)
        # The node on the surface that each contribution belongs to, the place where it acts and
        # the cells that a load reserves. They differ from these only on curved or slanted faces.
        self._front, self._spots, self._layer = self.nodes, self.points, self.cells

    @property
    def _reaches_behind(self):
        """Whether a load also acts on nodes behind the surface, as it did not before 0.7.0."""
        return bool((self._front != self.nodes).any())

    @property
    def area(self):
        return float(self.weights.sum())

    @property
    def points(self):
        return self.origin + self.nodes * self.pitch

    @property
    def centroid(self):
        return np.average(self.points, axis=0, weights=self.weights)


class Grid:
    """A voxel domain. Origin is the minimum corner of cell [0, 0, 0].

    part is the closed surface that load_step, from_cad or load_stl sampled, as a
    trimesh mesh in the coordinates of the domain. Other grids have none.
    """

    part = None

    def __init__(self, inside, origin=(0, 0, 0), pitch=1.0, unit="mm"):
        self.origin, self.pitch, self.unit = _frame(origin, pitch, unit)
        self.inside = np.array(inside, copy=True)
        if self.inside.dtype != bool or self.inside.ndim != 3 or not self.inside.any():
            raise ValueError("inside must be a nonempty 3D boolean mask")
        self.inside.setflags(write=False)

    @property
    def shape(self):
        return self.inside.shape

    @property
    def dimensions(self):
        ny, nx, nz = self.shape
        return nx, ny, nz

    @property
    def bounds(self):
        return np.array([self.origin, self.origin + np.array(self.dimensions) * self.pitch])

    def faces(self, side, *, where=None):
        """Select material on an exterior grid plane. Optional where is a cell mask."""
        if side not in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            raise ValueError("Choose xmin, xmax, ymin, ymax, zmin or zmax")
        axis = "xyz".index(side[0])
        high = side.endswith("max")
        cells = np.zeros_like(self.inside)
        sl = [slice(None)] * 3
        sl[(1, 0, 2)[axis]] = -1 if high else 0
        cells[tuple(sl)] = self.inside[tuple(sl)]
        if where is not None:
            where = np.asarray(where)
            if where.shape != self.shape or where.dtype != bool:
                raise ValueError("where must be a boolean cell mask")
            cells &= where
        corners = np.argwhere(cells)[:, [1, 0, 2]]
        corners[:, axis] += int(high)
        axes = np.delete(np.eye(3, dtype=int), axis, axis=0)
        offsets = np.array([[0, 0, 0], axes[0], axes[1], axes.sum(axis=0)])
        nodes = (corners[:, None, :] + offsets).reshape(-1, 3)
        normals = np.zeros_like(nodes, dtype=float)
        normals[:, axis] = 1 if high else -1
        return Surface(
            nodes,
            np.full(len(nodes), self.pitch**2 / 4.0),
            normals,
            cells,
            origin=self.origin,
            pitch=self.pitch,
            unit=self.unit,
        )


class Box(Grid):
    """Rectangular domain with a whole number of cubic elements along each axis."""

    def __init__(self, x, y, z, *, pitch=1.0, origin=(0, 0, 0), unit="mm"):
        sizes = _xyz((x, y, z), "dimensions") / _positive(pitch, "pitch")
        if np.any(sizes < 1 - 1e-10) or not np.allclose(sizes, np.rint(sizes), atol=1e-9, rtol=0):
            raise ValueError("Box dimensions must be positive multiples of pitch")
        nx, ny, nz = np.rint(sizes).astype(int)
        super().__init__(np.ones((ny, nx, nz), bool), origin, pitch, unit)


def load_stl(path, *, pitch, unit="mm"):
    """Voxelize a closed STL with its original translation. STL has no intrinsic unit.

    Bodies of one file may overlap and count as one.
    """
    import trimesh

    from .utils.stl_sampling import drop_collapsed, sample_stl

    pitch = _positive(pitch, "pitch")
    mesh = trimesh.load_mesh(path, file_type="stl", process=False)
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("Expected a nonempty STL with finite vertices")
    origin = mesh.bounds[0]
    # One cell for each interval of length pitch, including the last partial
    # interval. Allow the rounding error of binary STL's float32 coordinates.
    rounding = np.spacing(np.abs(mesh.bounds).astype(np.float32)).astype(float).sum(axis=0) / 2
    if not np.isfinite(rounding).all() or (rounding >= pitch).any():
        raise ValueError("Grid pitch is too small for the STL coordinates")

    def sample(pitch):
        nx, ny, nz = np.maximum(1, np.ceil((mesh.extents - rounding) / pitch)).astype(int)
        return sample_stl(path, (ny, nx, nz), stl_origin=origin, pitch=pitch, overlap=True)

    inside, stats = sample(pitch)
    if stats["ambiguous_centres"]:
        # Faces at round numbers pass through the centres of round cells. The first pitch
        # that is a little smaller nearly always misses them.
        advice = "Choose a different pitch"
        for percent in range(1, 6):
            other = float(f"{pitch * (1 - percent / 100):.3g}")
            try:
                crossed = sample(other)[1]["ambiguous_centres"]
            except ValueError:
                continue
            if not crossed:
                advice = f"Use pitch={other:g} instead"
                break
        raise ValueError(f"STL crosses cell centres at pitch={pitch:g}. {advice}")
    grid = Grid(inside, origin, pitch, unit)
    grid.part = drop_collapsed(trimesh.Trimesh(mesh.vertices, mesh.faces))
    return grid
