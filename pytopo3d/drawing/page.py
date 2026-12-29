"""Pack a drawing for view.js as HTML that loads nothing else.

A still picture and the caption come first. They stay where scripts or WebGL are missing.
"""

import base64
import gzip
import json
import re
import uuid
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np

from .outline import unit
from .picture import FONTS, HEIGHT, WIDTH
from .surface import tone

STYLE = """
div.pt3d{max-width:%dpx;font:17px/1.3 'Old Standard PT',serif;color:#000;background:#fff}
div.pt3d.dark{color:#fff;background:#0D1117}
div.pt3d>div{position:relative;overflow:hidden}
div.pt3d img{display:block;width:100%%;height:auto;margin:0}
div.pt3d canvas{display:block;cursor:grab;touch-action:none}
div.pt3d canvas:active{cursor:grabbing}
div.pt3d i{position:absolute;left:0;top:0;font-size:15px;line-height:1;opacity:0;pointer-events:none;color:#555}
div.pt3d.dark i{color:#B7BBC0}
div.pt3d>p{display:flex;flex-wrap:wrap;justify-content:space-between;gap:0 24px;margin:10px 0 0;padding:0 1px;font:inherit;color:inherit}
div.pt3d button{all:unset;cursor:pointer;font-style:italic;text-decoration:underline 1px;text-underline-offset:3px}
div.pt3d button:focus-visible{outline:1px solid currentColor;outline-offset:2px}
""" % WIDTH


class _Blob:
    """Arrays one after the other. The header keeps [offset, type, rows, columns] for each."""

    def __init__(self):
        self.bytes, self.size = [], 0

    def add(self, array):
        # Neighbours are alike. Differences and separate bytes make them easy to compress.
        array = np.ascontiguousarray(array)
        step = np.diff(array, axis=0, prepend=np.zeros((1, array.shape[1]), array.dtype))
        data = step.view(np.uint8).reshape(len(array), array.shape[1], array.itemsize).transpose(1, 2, 0).tobytes()
        self.bytes.append(data)
        self.size += len(data)
        return [self.size - len(data), array.dtype.char, *array.shape]


def _positions(points, size):
    """Sixteen bits for the box and one cell around it."""
    return np.round(np.clip((points + 1) / (size + 2), 0, 1) * 65535).astype(np.uint16)


def _mesh(blob, vertices, normals, faces, grey, size):
    # Corners in the order in which the triangles use them.
    corners, first = np.unique(faces.ravel(), return_index=True)
    order = corners[np.argsort(first)]
    new = np.empty(len(vertices), np.uint32 if len(order) > 65535 else np.uint16)
    new[order] = np.arange(len(order))
    q = np.c_[np.round(normals[order] * 127), np.round(np.clip(grey[order], 0, 1) * 127)].astype(np.int8)
    return dict(
        v=blob.add(_positions(vertices[order], size)), q=blob.add(q), f=blob.add(new[faces].reshape(-1, 1))
    )


def _state(blob, shape, size):
    out = dict(name=shape.name)
    if not len(shape.faces):
        return out
    out.update(_mesh(blob, shape.vertices, shape.normals, shape.faces, tone(shape.light), size))
    if shape.edges:
        out["r"] = blob.add(_positions(np.concatenate([p for p, _ in shape.edges]), size))
        out["k"] = [[len(p), int(np.abs(n).argmax()), int(n.sum())] for p, n in shape.edges]
    return out


def _numbers(a, digits=3):
    return np.round(np.asarray(a, float), digits).tolist()


def _region(blob, region, size, surface=True):
    out = dict(
        edges=[[_numbers(x) for x in edge] for edge in region.edges],
        curves=[_numbers(curve) for curve in region.curves],
        creases=[_numbers(line) for line in region.creases],
        flip=region.axis == 1,
        axes=region.axes,
        ends=_numbers([region.vertices.min(0), region.vertices.max(0)]),
        middle=_numbers(region.middle),
    )
    if surface or not (region.plain or region.curves):
        hatched = np.ones(len(region.vertices))  # but not the wall of a hole
        hatched[region.faces[region.inner]] = 0
        normals = _joined(region.vertices, region.normals)
        out.update(_mesh(blob, region.vertices, normals, region.faces, hatched, size))
    return out


def _joined(vertices, normals):
    """One direction for all corners at a place, so that an outline grown along it has no gaps."""
    _, place = np.unique(np.round(vertices * 1024).astype(int), axis=0, return_inverse=True)
    place = place.ravel()
    return unit(np.stack([np.bincount(place, normals[:, i])[place] for i in range(3)], 1))


def pack(conditions, states, *, view, step, theme):
    """Everything view.js needs, compressed and in base64."""
    c, size, blob = conditions, conditions.size, _Blob()
    header = dict(
        box=size.astype(int).tolist(),
        view=list(view),
        step=step,
        theme=theme,
        height=HEIGHT,
        states=[_state(blob, s, size) for s in states],
        blocks=[_region(blob, r, size) for r in c.blocks],
        reserved=[_region(blob, r, size) for r in c.reserved],
        passages=[_region(blob, r, size, surface=False) for r in c.passages],
        space=_region(blob, c.space, size),
        boxed=c.boxed,
        solid=dict(shape=c.solid.shape, cells=blob.add(c.solid.astype(np.int8).reshape(-1, 1))),
        openings=[dict(points=_numbers(p), normal=_numbers(n)) for p, n in c.openings],
        supports=[
            dict(
                points=_numbers(s.points),
                ways=_numbers(s.ways),
                axes=s.axes,
                loop=s.loop,
                holes=[_numbers(path) for path in s.holes],
                named=s.named,
                busy=s.busy.astype(int).tolist(),
            )
            for s in c.supports
        ],
        loads=[
            dict(
                points=_numbers(l.points),
                directions=_numbers(l.directions, 5),
                push=l.push,
                size=l.size,
                line=None if l.line is None else _numbers(l.line),
                outlines=[_numbers(p) for p in l.outlines],
            )
            for l in c.loads
        ],
        turns=[
            dict(
                centre=_numbers(t.centre),
                axis=_numbers(t.axis, 5),
                radius=round(float(t.radius), 3),
                normal=None if t.normal is None else _numbers(t.normal, 5),
                start=None if t.start is None else _numbers(t.start, 5),
                ends=None if t.ends is None else _numbers(t.ends),
                size=t.size,
                outlines=[_numbers(p) for p in t.outlines],
            )
            for t in c.turns
        ],
    )
    text = json.dumps(header, separators=(",", ":")).encode()
    data = len(text).to_bytes(4, "little") + text + b"".join(blob.bytes)
    return base64.b64encode(gzip.compress(data, 6, mtime=0)).decode()


@lru_cache
def _script():
    text = Path(__file__).with_name("view.js").read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"^\s*//.*$|\s{2,}//.*$", "", text, flags=re.M)
    return re.sub(r"\n\s*", "\n", text).strip()


@lru_cache
def _fonts():
    """Two small cuts of Old Standard TT with the letters of the captions and of the axes.

    pyftsubset OldStandard-Regular.ttf --layout-features=kern --flavor=woff
        --text=" %+,.0123456789abcdefghijklmnopqrstuvwxyz×" --output-file=caption.woff
    pyftsubset OldStandard-Italic.ttf --layout-features=kern --flavor=woff
        --text="aelprxyz" --output-file=axes.woff
    """
    out = "/* Old Standard, Copyright 2011 The Old Standard Project Authors, SIL OFL 1.1 */"
    for name, style in (("caption", "normal"), ("axes", "italic")):
        data = base64.b64encode((FONTS / f"{name}.woff").read_bytes()).decode()
        out += f"@font-face{{font-family:'Old Standard PT';font-style:{style};src:url(data:font/woff;base64,{data})}}"
    return out


def fragment(data, still, left, right, theme):
    """One drawing as HTML for a notebook. still is a PNG of the same picture."""
    name = "pt3d-" + uuid.uuid4().hex[:12]
    image = base64.b64encode(still).decode()
    dark = " dark" if theme == "dark" else ""
    return (
        f"<style>{_fonts()}{STYLE}</style>"
        f'<div class="pt3d{dark}" id="{name}"><div>'
        f'<img alt="{escape(left)}" src="data:image/png;base64,{image}">'
        f'<canvas width="0" height="0" role="img" aria-label="{escape(left)}"></canvas></div>'
        f'<p><span>{escape(left)}</span><span class="count">{escape(right)}</span></p></div>'
        f"<script>(function(){{{_script()}\n"
        f'show(document.getElementById("{name}"),"{data}")}})()</script>'
    )


def document(body, title, theme):
    """A page of its own. An automatic theme follows the browser."""
    dark = "body{background:#0D1117}"
    style = {"light": "", "dark": dark, "auto": f"@media(prefers-color-scheme:dark){{{dark}}}"}[theme]
    scheme = "light dark" if theme == "auto" else theme
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f'<meta name="color-scheme" content="{scheme}"><title>{escape(title)}</title>'
        f"<style>body{{margin:20px;background:#fff}}{style}</style></head><body>{body}</body></html>\n"
    )
