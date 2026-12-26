"""Draw a problem and its design. What was given is drawn as lines, what was found as shade."""

import io
from functools import cached_property
from pathlib import Path

import numpy as np

from ..core.physical import unproject
from ..problem import Problem
from . import page
from .conditions import Conditions, read
from .outline import Region
from .picture import Picture, Stage, film
from .surface import Run, Shape, contour_step, shape

THEMES = ("auto", "light", "dark")


def draw(problem, design=None, *, info=None, view=(-55, 28), theme="auto", case=None):
    """Draw the loads, supports and passages of a problem, and a design if there is one.

    The Drawing shows itself in a notebook, where it turns under the pointer. Anywhere
    else use save. Without a design it shows the conditions alone, to check them before
    a solve. Neither the problem nor the design is changed.

    design is a Result or a physical density array [y, x, z]. For an array from top3d
    pass its info as well. A saved history adds a replay to the notebook, the page and
    the GIF. view is the azimuth and elevation of the viewer in degrees. An automatic
    theme follows the notebook or the browser. Pictures are then light. case shows the
    loads of one load case alone, with those that always act.

    The surface runs between the cell centres at a density of 0.5 and ends at the faces
    of the design space. The exported STL ends up to half a cell further in and encloses
    another volume. Check a design to submit through its STL.
    """
    from ..research import Result, _field

    if not isinstance(problem, Problem):
        raise TypeError("draw needs a Problem. For top3d arrays use Problem.from_cells")
    if isinstance(design, Result):
        if info is not None:
            raise ValueError("A Result has its own info")
        info = design.info
    elif design is None and info is not None:
        raise ValueError("info describes a design. Pass the density as well")
    density = None if design is None else _field(problem, design)
    return Drawing(problem, density, info=info, view=view, theme=theme, case=case)


class Drawing:
    """A picture of a problem and its design. topo.draw makes one.

    Display it as the last line of a notebook cell or save it as .png, .html or .gif.
    """

    def __init__(self, problem, density=None, *, info=None, view=(-55, 28), theme="auto", level=0.5, case=None):
        if theme not in THEMES:
            raise ValueError(f"theme must be one of {', '.join(THEMES)}")
        self._view = tuple(float(a) for a in view)
        if len(self._view) != 2 or not np.isfinite(self._view).all() or abs(self._view[1]) > 90:
            raise ValueError("view needs an azimuth and an elevation from -90 to 90 degrees")
        _check_arrays(problem)
        self._theme = theme
        self._conditions = read(problem, case)
        info = info or {}
        # Keep what the drawing needs. Later changes to the problem or the array do not reach it.
        states, updates, betas = _history(info, density)
        # The layers of a printed part come after the projection. To undo all of it would bring out
        # their pattern on the surface.
        most = 4.0 if problem._upward else np.inf
        beta = min(info.get("projection_beta") or 0.0, most)
        betas = [min(b, most) for b in betas]
        level = np.clip(float(level), 1e-6, 1 - 1e-6)
        self._level = _before_projection(np.array([[[level]]]), beta).item()
        self._density = None if density is None else _turned(density, beta)
        self._saved = len(states)
        turned = [_turned(s, b) for s, b in zip(states, betas)] if len(states) > 1 else None
        self._run = Run(turned, updates, self._level, not info.get("initial_guess")) if turned else None
        self._detail = _describe(problem, density, info, self._conditions.available)
        self._held = self._conditions.held()
        self._stage = Stage(self._conditions, self._view)
        self._step = contour_step(self._stage.scale, self._view[1])

    def __repr__(self):
        return f"Drawing({self._conditions.caption}, {self._detail})"

    def save(self, path, *, scale=None, fps=5, frames=50):
        """Write .png, .html or .gif, as the name says, and return the path.

        scale is the number of pixels to a pixel of the page, which measures 838 x 440.
        It is 2 for a PNG and 1 for a GIF. A GIF needs a saved history. Each frame shows
        one saved state as lines, and the last one the design with its shade. A longer
        history is thinned out to this many frames.
        """
        path = Path(path)
        kind = path.suffix.lower()
        if kind not in (".png", ".html", ".gif"):
            raise ValueError("Save a drawing as .png, .html or .gif")
        if kind == ".html":
            title = f"{self._conditions.caption}, {self._detail}"
            path.write_text(page.document(self._fragment(), title, self._theme), encoding="utf-8")
            return path
        scale = scale or (2 if kind == ".png" else 1)
        if isinstance(scale, bool) or int(scale) != scale or not 1 <= scale <= 8:
            raise ValueError("scale must be a whole number from 1 to 8")
        if kind == ".png":
            self._picture(self._design, int(scale)).save(path, optimize=True)
            return path
        if not self._saved:
            raise ValueError("A GIF needs a history. Solve with save_history=True")
        if not 1 <= fps <= 100 or isinstance(frames, bool) or int(frames) != frames or frames < 2:
            raise ValueError("Use 1 to 100 frames per second and at least two frames")
        chosen = np.linspace(0, self._saved - 1, min(int(frames), self._saved), dtype=int)
        self._film(path, chosen, int(scale), fps)
        return path

    def _repr_mimebundle_(self, include=None, exclude=None):
        import base64

        return {"text/html": self._fragment(), "image/png": base64.b64encode(self._still).decode()}

    # The parts, each made when it is first needed ---------------------------------------

    @cached_property
    def _design(self):
        """The surface at full detail, for files."""
        return self._surface(256)

    @cached_property
    def _screen(self):
        """The surface for the page. A small design is the same one."""
        return self._design if max(self._conditions.size) <= 96 else self._surface(96)

    def _surface(self, longest):
        if self._density is None:
            return None
        name = f"{int(self._run.iterations[-1]):,}" if self._run else ""
        options = dict(level=self._level, held=self._held, longest=longest, name=name)
        return shape(self._density, self._view, **options)

    def _picture(self, design, scale, *, lit=True, over=2):
        night = self._theme == "dark"
        options = dict(shape=design, lit=lit, night=night, step=self._step, fine=scale * over)
        return Picture(self._conditions, self._view, **options).picture(scale)

    @cached_property
    def _still(self):
        """A small PNG for the notebook, in few greys."""
        out = io.BytesIO()
        self._picture(self._screen, 1).quantize(48).save(out, "PNG", optimize=True)
        return out.getvalue()

    def _fragment(self):
        states = []
        if self._density is not None:
            if self._run:
                states = [self._run.shape(u, t, held=self._held) for u, t in self._run.moments()]
            states.append(self._screen)
        data = page.pack(self._conditions, states, view=self._view, step=self._step, theme=self._theme)
        return page.fragment(data, self._still, self._conditions.caption, self._detail, self._theme)

    def _film(self, path, chosen, scale, fps):
        pages = []
        for i in chosen[:-1]:
            update = self._run.iterations[i]
            state = self._run.shape(update, i / (self._saved - 1), held=self._held, exact=True)
            pages.append((self._picture(state, scale, lit=False), f"update {update:,}"))
        pages.append((self._picture(self._design, scale), self._detail.split(", ", 1)[-1]))
        film(path, pages, self._conditions.caption, scale, fps, self._theme == "dark")


def save_space(inside, path, *, view=(-55, 28)):
    """Save a picture of the cells [y, x, z] a design may use, as lines."""
    cells = np.moveaxis(np.asarray(inside, bool), 0, 1)
    region, size = Region(cells), np.array(cells.shape, float)
    box = Region(np.ones(cells.shape, bool))
    nothing = Conditions(size, box, [], [], [], [], [], [], (0, 0), int(cells.sum()))
    edges = [(np.array([a, b]), np.zeros(3)) for a, b, *_ in region.edges]
    edges += [(np.r_[curve, curve[:1]], np.zeros(3)) for curve in region.curves]
    light = np.ones(len(region.vertices))
    body = Shape(region.vertices, region.normals, region.faces, light, edges)
    Picture(nothing, view, shape=body, lit=False).picture().save(path, optimize=True)


def _check_arrays(problem):
    """Shapes and numbers only. An unfinished problem can be drawn to see what is missing."""
    shape = problem.domain.shape
    nodes = tuple(n + 1 for n in shape) + (3,)
    for name, expected in (
        ("excluded", shape),
        ("solid_mask", shape),
        ("fixed_dofs", nodes),
        ("nodal_forces", nodes),
    ):
        if np.shape(getattr(problem, name)) != expected:
            raise ValueError(f"Invalid {name} array")
    if not all(np.isfinite(f).all() for f in problem.cases.values()):
        raise ValueError("Expected finite forces")


def _before_projection(density, beta):
    """The projection drives densities to 0 and 1, which shows as steps. The field before it
    passes 0.5 in the same places and changes smoothly between them."""
    return unproject(density, beta) if beta else np.array(density, float)


def _turned(density, beta):
    return np.moveaxis(_before_projection(density, beta), 0, 1)


def _history(info, density):
    """Saved states, their update numbers and the projection of each."""
    states = info.get("density_history") or []
    if density is None or not len(states):
        return [], [], []
    if np.shape(states[-1]) != density.shape or not np.allclose(states[-1], density, rtol=0, atol=1e-6):
        raise ValueError("The history in info ends in another design")
    return states, info["iteration_history"], info.get("beta_history") or [0.0] * len(states)


def _describe(problem, density, info, available):
    """What the caption says about the design: material, cells and how the run ended."""
    grid = " × ".join(f"{n:,}" for n in problem.domain.dimensions)
    if available == problem.domain.inside.size:
        cells = f"{grid} cells"
    else:
        cells = f"{available:,} free cells"
    if density is None:
        if problem._own_goal:
            return f"{problem._own_goal[1]} in {cells}"
        if problem.volume_fraction is None:
            return f"as light as possible in {cells}"
        return f"up to {100 * problem.volume_fraction:.3g}% of {cells}"
    share = float(density[~problem.obstacle_mask].mean()) if available else 0.0
    text = f"{100 * share:.3g}% of {cells}"
    if "stop_reason" in info:
        ended = "converged in" if info["stop_reason"] == "converged" else "stopped after"
        updates = int(info["iterations"])
        text += f", {ended} {updates:,} update{'s' * (updates != 1)}"
    return text
