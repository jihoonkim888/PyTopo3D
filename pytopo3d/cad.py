"""Optional Open CASCADE adapter for a single solid and its boundary faces."""

from functools import cached_property
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from .geometry import Grid, Surface, _frame, _positive, _xyz
from .utils.stl_sampling import drop_collapsed

_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
FUZZY = 1e-5  # mm. A cut that nearly touches a drawn face otherwise loses whole bodies
_BINDINGS = "OCP", "nanocct"  # CadQuery uses the first, build123d the second since 0.15


def _kernel(shape=None):
    """The Open CASCADE bindings that made a shape, or else the installed ones."""
    if shape is not None:
        name = type(shape).__module__.split(".")[0]
        if name not in _BINDINGS:
            raise TypeError("Expected a CadQuery, build123d or OCP solid")
        return import_module(name)
    # Do not load a second native Open CASCADE runtime to read a STEP file
    # or make a box in a process that already uses one (e.g. build123d).
    for name in _BINDINGS:
        if sys.modules.get(name) is not None:
            return sys.modules[name]
    for name in _BINDINGS:
        try:
            return import_module(name)
        except ImportError as exc:
            missing = exc
    raise ImportError("STEP and CAD input require the pytopo3d[cad] extra") from missing


def _coords(point):
    """Numbers of a point or direction. What Coord() returns depends on the bindings."""
    return np.array([point.X(), point.Y(), point.Z()])


def _solid(shape):
    """Unwrap one CadQuery workplane, CadQuery/build123d shape or OCP solid."""
    if hasattr(shape, "vals"):
        stack = shape.vals()
        if len(stack) != 1:
            raise ValueError("Expected one solid on the workplane")
        shape = stack[0]
    raw = getattr(shape, "wrapped", shape)
    oc = _kernel(raw)
    if not isinstance(raw, oc.TopoDS.TopoDS_Shape) or raw.IsNull():
        raise TypeError("Expected a CadQuery, build123d or OCP solid")
    while raw.ShapeType() == oc.TopAbs.TopAbs_COMPOUND:
        it = oc.TopoDS.TopoDS_Iterator(raw)
        if not it.More():
            raise ValueError("Empty CAD compound")
        raw = it.Value()
        it.Next()
        if it.More():
            raise ValueError("Expected a single CAD solid, not an assembly")
    if (
        raw.ShapeType() != oc.TopAbs.TopAbs_SOLID
        or not oc.BRepCheck.BRepCheck_Analyzer(raw).IsValid()
    ):
        raise ValueError("Expected a valid CAD solid")
    shells = oc.TopExp.TopExp_Explorer(raw, oc.TopAbs.TopAbs_SHELL)
    while shells.More():
        if not oc.BRep.BRep_Tool.IsClosed_s(shells.Current()):
            raise ValueError("Expected a solid with closed boundary shells")
        shells.Next()
    props = oc.GProp.GProp_GProps()
    oc.BRepGProp.BRepGProp.VolumeProperties_s(raw, props)
    if not 0 < props.Mass() < np.inf:
        raise ValueError("Expected a finite solid with positive signed volume")
    return raw


def surface_mesh(shape, *, unit, tolerance):
    """One closed trimesh mesh of a solid. Curves stay within the tolerance and 0.1 rad."""
    import trimesh

    solid, scale = _solid(shape), _MM[unit]
    oc = _kernel(solid)
    oc.BRepMesh.BRepMesh_IncrementalMesh(solid, tolerance * scale, False, 0.1, True)
    points, faces, count = [], [], 0
    for face in _faces(solid):
        place = oc.TopLoc.TopLoc_Location()
        mesh = oc.BRep.BRep_Tool.Triangulation_s(face, place)
        if mesh is None:
            raise ValueError("The CAD kernel could not mesh a face of the solid")
        move = place.Transformation()
        points += [_coords(mesh.Node(i + 1).Transformed(move)) for i in range(mesh.NbNodes())]
        corners = np.array([mesh.Triangle(i + 1).Get() for i in range(mesh.NbTriangles())])
        turn = -1 if face.Orientation() == oc.TopAbs.TopAbs_REVERSED else 1
        faces.append(corners.reshape(-1, 3)[:, ::turn] - 1 + count)
        count = len(points)
    return drop_collapsed(trimesh.Trimesh(np.array(points) / scale, np.concatenate(faces)))


def box_solid(bounds, *, unit):
    """A box between two corners, as a CAD solid in millimetres."""
    oc, scale = _kernel(), _MM[unit]
    low, high = (oc.gp.gp_Pnt(*map(float, p)) for p in np.asarray(bounds) * scale)
    return oc.BRepPrimAPI.BRepPrimAPI_MakeBox(low, high).Solid()


def cut_solid(solid, bodies, *, unit):
    """Cut a solid once with closed triangle meshes and return the solids that remain.

    Each body is a list of its outer surface and those of its cavities. Every triangle
    becomes one flat face. What is left of the faces of the solid stays exactly as it was.
    """
    solid, cutters = _solid(solid), []
    oc = _kernel(solid)
    for surfaces in bodies:
        made = oc.BRepBuilderAPI.BRepBuilderAPI_MakeSolid()
        for mesh in surfaces:
            made.Add(_shell(oc, mesh, _MM[unit]))
        cutters.append(made.Solid())
        oc.BRepLib.BRepLib.OrientClosedSolid_s(cutters[-1])
    common = oc.BRepAlgoAPI.BRepAlgoAPI_Common()
    common.SetArguments(_shapes(oc, [solid]))
    common.SetTools(_shapes(oc, cutters))
    common.SetFuzzyValue(FUZZY)
    common.Build()
    if not common.IsDone():
        raise ValueError("The CAD kernel could not cut the part. Save the design as STL")
    return _all(common.Shape(), oc.TopAbs.TopAbs_SOLID)


def _shapes(oc, items):
    """OCP 7, OCP 8 and nanocct expose the same shape list under different names."""
    named = getattr(oc.TopTools, "TopTools_ListOfShape", None)
    if named is None:
        named = getattr(getattr(oc, "collections", None), "List_TopoDS_Shape", None)
    out = named() if named else oc.NCollection.NCollection_List[oc.TopoDS.TopoDS_Shape]()
    for item in items:
        out.Append(item)
    return out


def _shell(oc, mesh, scale):
    """A closed triangle mesh as a shell of flat faces."""
    api = oc.BRepBuilderAPI
    points = (mesh.vertices * scale).tolist()
    corners = [api.BRepBuilderAPI_MakeVertex(oc.gp.gp_Pnt(*p)).Vertex() for p in points]
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces] * scale, 1, 0)
    normals = np.cross(b - a, c - a)
    edges, builder, shell = {}, oc.BRep.BRep_Builder(), oc.TopoDS.TopoDS_Shell()
    builder.MakeShell(shell)
    for triangle, normal in zip(mesh.faces.tolist(), normals.tolist()):
        wire = api.BRepBuilderAPI_MakeWire()
        for i, j in zip(triangle, triangle[1:] + triangle[:1]):
            ends = (i, j) if i < j else (j, i)
            if ends not in edges:
                edges[ends] = api.BRepBuilderAPI_MakeEdge(*(corners[k] for k in ends)).Edge()
            wire.Add(edges[ends])
        plane = oc.gp.gp_Pln(oc.gp.gp_Pnt(*points[triangle[0]]), oc.gp.gp_Dir(*normal))
        builder.Add(shell, api.BRepBuilderAPI_MakeFace(plane, wire.Wire(), True).Face())
    shell.Closed(True)
    return shell


def _all(shape, kind):
    """Every part of this kind in a shape."""
    explorer, found = _kernel(shape).TopExp.TopExp_Explorer(shape, kind), []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def solid_volume(solid):
    """Volume of a CAD solid in mm³, or zero if the kernel finds a fault in it."""
    oc = _kernel(solid)
    if not oc.BRepCheck.BRepCheck_Analyzer(solid).IsValid():
        return 0.0
    props = oc.GProp.GProp_GProps()
    oc.BRepGProp.BRepGProp.VolumeProperties_s(solid, props)
    return props.Mass()


def write_step(solids, path):
    """Write CAD solids in millimetres to a new STEP file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    oc = _kernel(solids[0])
    # The writer reports every step on the terminal unless its printers are told not to.
    printers = [(p, p.GetTraceLevel()) for p in oc.Message.Message.DefaultMessenger_s().Printers()]
    for printer, _ in printers:
        printer.SetTraceLevel(oc.Message.Message_Gravity.Message_Alarm)
    try:
        writer = oc.STEPControl.STEPControl_Writer()
        for solid in solids:
            writer.Transfer(solid, oc.STEPControl.STEPControl_StepModelType.STEPControl_AsIs)
        written = writer.Write(str(path)) == oc.IFSelect.IFSelect_RetDone
    finally:
        for printer, level in printers:
            printer.SetTraceLevel(level)
    if not written:
        raise OSError(f"Could not write {path}")


def _faces(solid):
    """The faces of a solid with their own type."""
    oc = _kernel(solid)
    # OCP 7.9 renamed Face_s to Face, and nanocct has it in the module. CadQuery adds
    # the old alias on import, but reading a STEP file must work without importing it.
    casts = getattr(oc.TopoDS, "TopoDS", oc.TopoDS)
    cast = getattr(casts, "Face_s", None) or casts.Face
    explorer = oc.TopExp.TopExp_Explorer(solid, oc.TopAbs.TopAbs_FACE)
    while explorer.More():
        yield cast(explorer.Current())
        explorer.Next()


def _reader(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    oc = _kernel()
    reader = oc.STEPControl.STEPControl_Reader()
    if reader.ReadFile(str(path)) != oc.IFSelect.IFSelect_RetDone:
        raise ValueError("Could not read STEP file")
    reader.SetSystemLengthUnit(1.0)  # OCCT transfers the file's declared units to mm.
    return reader


def read_step(path):
    """The one solid of a STEP file, in millimetres."""
    reader = _reader(path)
    if reader.NbRootsForTransfer() != 1 or reader.TransferRoots() != 1 or reader.NbShapes() != 1:
        raise ValueError("Expected one transferable STEP shape")
    return reader.OneShape()


def read_solids(path):
    """All solids of a STEP file, in millimetres."""
    reader = _reader(path)
    reader.TransferRoots()
    shapes = [reader.Shape(i + 1) for i in range(reader.NbShapes())]
    return [solid for shape in shapes for solid in _all(shape, _kernel(shape).TopAbs.TopAbs_SOLID)]


def load_step(path, *, pitch, unit="mm"):
    """Read one STEP solid. Coordinates and pitch are expressed in the requested unit."""
    return from_cad(read_step(path), pitch=pitch, unit=unit)


def from_cad(shape, *, pitch, unit="mm"):
    """Sample one solid. Native CadQuery/build123d/OCP numbers are millimetres."""
    return CADGrid(_solid(shape), pitch=pitch, unit=unit)


def _sample(solid, dimensions, origin, step):
    """Classify cell centres in native millimetres, including points on the solid."""
    oc = _kernel(solid)
    classifier = oc.BRepClass3d.BRepClass3d_SolidClassifier(solid)
    point = oc.gp.gp_Pnt()
    inside = np.empty(dimensions, dtype=bool)
    axes = [lo + (np.arange(n) + 0.5) * step for lo, n in zip(origin, dimensions)]
    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            for k, z in enumerate(axes[2]):
                point.SetCoord(x, y, z)
                classifier.Perform(point, oc.Precision.Precision.Confusion_s())
                state = classifier.State()
                if state == oc.TopAbs.TopAbs_UNKNOWN:
                    raise ValueError("Could not classify CAD cell")
                inside[i, j, k] = state != oc.TopAbs.TopAbs_OUT
    return inside.swapaxes(0, 1)


def _exterior(inside):
    """Yield grid faces shared by an accepted and rejected cell, in XYZ order."""
    xyz = inside.swapaxes(0, 1)
    for axis in range(3):
        for sign in (-1, 1):
            neighbour = np.roll(xyz, -sign, axis=axis)
            edge = [slice(None)] * 3
            edge[axis] = -1 if sign == 1 else 0
            neighbour[tuple(edge)] = False
            direction = np.eye(3, dtype=int)[axis] * sign
            tangents = np.delete(np.eye(3, dtype=int), axis, axis=0)
            corners = np.array([[0, 0, 0], *tangents, tangents.sum(axis=0)])
            yield np.argwhere(xyz & ~neighbour), direction, corners + np.maximum(direction, 0)


def _joined(cells, inside):
    """Cells next to a face, and the one in the corner between two of them that only share an edge.

    A round face runs in steps, and the layer behind it would otherwise fall apart there.
    """
    layer = cells.copy()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for turn in (1, -1):
            out, c, i = (np.moveaxis(x, (a, b), (0, 1))[:, ::turn] for x in (layer, cells, inside))
            diagonal = c[:-1, :-1] & c[1:, 1:]
            out[:-1, 1:] |= diagonal & i[:-1, 1:] & ~i[1:, :-1]
            out[1:, :-1] |= diagonal & i[1:, :-1] & ~i[:-1, 1:]
    return layer


class _Face:
    def __init__(self, face):
        oc = _kernel(face)
        self.face = face
        self.surface = oc.BRepAdaptor.BRepAdaptor_Surface(face)
        kind = self.surface.GetType()
        self.sign = -1 if face.Orientation() == oc.TopAbs.TopAbs_REVERSED else 1
        self.normal = self.radius = None
        if kind == oc.GeomAbs.GeomAbs_Plane:
            self.kind = "plane"
            plane = self.surface.Plane()
            # Mirroring a CAD solid can reverse the parametric frame as well
            # as the topological face orientation. Both affect the normal.
            self.sign *= 1 if plane.Direct() else -1
            self.normal = self.sign * _coords(plane.Axis().Direction())
        elif kind == oc.GeomAbs.GeomAbs_Cylinder:
            self.kind = "cylinder"
            cylinder = self.surface.Cylinder()
            self.sign *= 1 if cylinder.Direct() else -1
            self.radius = cylinder.Radius()
            self.axis = _coords(cylinder.Axis().Direction())
            self.centre = _coords(cylinder.Location())
        else:
            self.kind = "other"

    def normal_at(self, point):
        if self.normal is not None:
            return self.normal
        delta = point - self.centre
        radial = delta - self.axis * (delta @ self.axis)
        return self.sign * radial / np.linalg.norm(radial)

    def contains_point(self, xyz):
        oc = _kernel(self.face)
        vertex = oc.BRepBuilderAPI.BRepBuilderAPI_MakeVertex(oc.gp.gp_Pnt(*xyz)).Vertex()
        distance = oc.BRepExtrema.BRepExtrema_DistShapeShape(vertex, self.face)
        return distance.IsDone() and distance.Value() <= oc.Precision.Precision.Confusion_s()


class CADSurface(Surface):
    """Grid surface with per-face transfer diagnostics in the grid's world units."""

    def __init__(self, *args, mapping, front, spots, layer, **kwargs):
        super().__init__(*args, **kwargs)
        self.mapping, self._front, self._spots, self._layer = mapping, front, spots, layer


class CADGrid(Grid):
    """A centre-sampled domain retaining its CAD solid for geometric selection."""

    def __init__(self, solid, *, pitch, unit):
        oc = _kernel(solid)
        _, pitch, unit = _frame((0, 0, 0), pitch, unit)
        self._scale = _MM[unit]
        bounds = oc.Bnd.Bnd_Box()
        oc.BRepBndLib.BRepBndLib.AddOptimal_s(solid, bounds, False, False)
        self._lo, self._hi = _coords(bounds.CornerMin()), _coords(bounds.CornerMax())
        step = pitch * self._scale
        if step <= oc.Precision.Precision.Confusion_s():
            raise ValueError("Pitch must exceed the CAD kernel tolerance")
        dims = tuple(int(np.ceil(d - 1e-10)) for d in (self._hi - self._lo) / step)
        inside = _sample(solid, dims, self._lo, step)
        super().__init__(inside, self._lo / self._scale, pitch, unit)
        self._solid = solid
        self._faces = [_Face(face) for face in _faces(solid)]

    @cached_property
    def part(self):
        """The solid as a closed mesh in the coordinates of the domain."""
        return surface_mesh(self._solid, unit=self.unit, tolerance=self.pitch / 200)

    def mask(self, shape):
        """Select cells in this domain also inside another CAD solid (native mm)."""
        mask = self.inside & _sample(
            _solid(shape), self.dimensions, self._lo, self.pitch * self._scale
        )
        if not mask.any():
            raise ValueError("No CAD cell centres lie in the selected region")
        return mask

    def faces(
        self,
        side=None,
        *,
        type=None,
        normal=None,
        radius=None,
        point=None,
        position=None,
        all=False,
    ):
        """Select trimmed plane or cylinder faces. Require one match unless all=True."""
        if side is not None:
            if (
                side not in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
                or normal is not None
                or position is not None
            ):
                raise ValueError("Use an axis side or normal/position criteria")
            position = side[1:]
            normal = np.eye(3)["xyz".index(side[0])] * (-1 if position == "min" else 1)
        if type not in (None, "plane", "cylinder") or position not in (None, "min", "max"):
            raise ValueError("Use type plane or cylinder and position min or max")
        if not isinstance(all, bool):
            raise TypeError("all must be a boolean")
        if position and normal is None:
            raise ValueError("position requires an axis-aligned normal")
        if not any(v is not None for v in (type, normal, radius, point)):
            raise ValueError("Supply at least one face selector")
        matches = [f for f in self._faces if type is None or type == f.kind]
        if normal is not None:
            direction = _xyz(normal, "normal")
            direction /= _positive(np.linalg.norm(direction), "normal length")
            matches = [
                f
                for f in matches
                if f.normal is not None and np.allclose(f.normal, direction, atol=1e-8, rtol=0)
            ]
            if position:
                axis = int(np.argmax(np.abs(direction)))
                if not np.isclose(abs(direction[axis]), 1.0, rtol=0, atol=1e-12):
                    raise ValueError("position requires an axis-aligned normal")
                bound = (self._lo if position == "min" else self._hi)[axis]
                matches = [
                    f
                    for f in matches
                    if abs(_coords(f.surface.Plane().Location())[axis] - bound) <= 1e-6
                ]
        if radius is not None:
            r = _positive(radius, "radius") * self._scale
            matches = [
                f
                for f in matches
                if f.radius is not None and np.isclose(f.radius, r, rtol=1e-9, atol=1e-7)
            ]
        if point is not None:
            xyz = _xyz(point, "point") * self._scale
            matches = [f for f in matches if f.contains_point(xyz)]
        if not matches:
            raise ValueError("No CAD face matches the selection")
        if len(matches) > 1 and not all:
            raise ValueError("Ambiguous CAD selection. Refine the query or set all=True")
        if any(f.kind == "other" for f in matches):
            raise ValueError("Only planar and cylindrical CAD faces can be mapped")
        cells = np.zeros_like(self.inside)
        nodes, areas, normals, front, spots, mapping = [], [], [], [], [], []
        exterior = list(_exterior(self.inside))
        for face in matches:
            found = self._transfer(face, exterior, cells)
            for collected, part in zip((nodes, areas, normals, front, spots, mapping), found):
                collected.append(part)
        return CADSurface(
            np.concatenate(nodes),
            np.concatenate(areas),
            np.concatenate(normals),
            cells,
            mapping=mapping,
            front=np.concatenate(front),
            spots=np.concatenate(spots),
            layer=_joined(cells, self.inside),
            origin=self.origin,
            pitch=self.pitch,
            unit=self.unit,
        )

    def _transfer(self, face, exterior, cells):
        oc = _kernel(face.face)
        tolerance = oc.Precision.Precision.Confusion_s()
        step = self.pitch * self._scale
        ray = oc.IntCurvesFace.IntCurvesFace_ShapeIntersector()
        ray.Load(face.face, tolerance)
        nodes, shares, weights, normals, front, spots, offsets = [], [], [], [], [], [], []
        for indices, direction, corners in exterior:
            if face.normal is not None and face.normal @ direction <= 0:
                continue
            axis = oc.gp.gp_Dir(*direction)
            for cell in indices:
                centre = self._lo + (cell + 0.5) * step
                line = oc.gp.gp_Lin(oc.gp.gp_Pnt(*centre), axis)
                ray.Perform(line, -tolerance, step + tolerance)
                if not ray.IsDone() or ray.NbPnt() > 1:
                    raise ValueError("Ambiguous CAD crossing. Refine the grid")
                if not ray.NbPnt():
                    continue
                normal = face.normal_at(_coords(ray.Pnt(1)))
                # The ray count scales with projected area. The second cosine
                # recovers area since the squared normal components sum to one.
                cosine = normal @ direction
                if cosine <= 1e-10:
                    continue
                # Spread the point over the corners of its cell by the shape functions of
                # the element. This keeps the force and its moment. A point on the grid
                # plane leaves the four corners behind it out.
                depth = 0.5 + ray.WParameter(1) / step
                depth = 1.0 if abs(depth - 1) < 1e-6 else depth
                nodes.append(np.concatenate([cell + corners, cell + corners - direction]))
                shares.append(np.repeat([depth / 4, (1 - depth) / 4], 4))
                front.append(np.tile(cell + corners, (2, 1)))
                spots.append(front[-1] + (depth - 1) * direction)
                normals.append(normal)
                weights.append(cosine * self.pitch**2)
                offsets.append(abs(ray.WParameter(1) - step / 2.0) / self._scale)
                cells[cell[1], cell[0], cell[2]] = True
        if not nodes:
            raise ValueError("Selected CAD face has no exposed grid faces. Refine the grid")

        props = oc.GProp.GProp_GProps()
        oc.BRepGProp.BRepGProp.SurfaceProperties_s(face.face, props)
        area = props.Mass() / self._scale**2
        centroid = _coords(props.CentreOfMass()) / self._scale
        sampled = float(np.sum(weights))
        a = np.concatenate(shares) * np.repeat(weights, 8) * (area / sampled)
        fields = np.vstack(nodes), a, np.repeat(normals, 8, axis=0), np.vstack(front), np.vstack(spots)
        xyz, a, normals, front, spots = (field[a != 0] for field in fields)
        mapped = np.average(self.origin + xyz * self.pitch, weights=a, axis=0)
        if abs(sampled / area - 1.0) > 0.25 or np.linalg.norm(mapped - centroid) > self.pitch:
            raise ValueError("Selected CAD face is under-resolved. Refine the grid")
        report = {
            "cad_area": area,
            "sampled_area": sampled,
            "cad_centroid": centroid.tolist(),
            "mapped_centroid": mapped.tolist(),
            "max_offset": max(offsets),
        }
        return xyz, a, normals, front, self.origin + spots * self.pitch, report
