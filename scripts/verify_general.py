"""Measure what docs/verification/general.md, printing.md and strength.md report.

Run `python -m scripts.verify_general [part ...]` from the repository root. The parts are
optimizers, cases, firm, light, thickness, supports, stress and step. They take from one
minute to half an hour on one thread.
"""

import argparse
import logging
import tempfile
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

import pytopo3d as topo
from pytopo3d.core import general
from pytopo3d.utils.assembly import incident_nodes

GREY = topo.OptimizationSettings(rmin=1.5)
SHARP = replace(GREY, projection=True, continuation_interval=40)


def cantilever(size, fraction, pitch=2.0):
    box = topo.Box(*(n * pitch for n in size), pitch=pitch)
    p = topo.Problem(box, volume_fraction=fraction, material=topo.Material(2000.0, 0.3))
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0, 0, -10))
    return p


def optimizers():
    """The same classic problems with optimality criteria and with moving asymptotes."""
    for size, fraction in (((16, 6, 6), 0.4), ((24, 8, 12), 0.3), ((30, 4, 15), 0.4)):
        p = cantilever(size, fraction)
        first = topo.optimize(p, GREY)
        p.limit_displacement(1e6)  # never matters, but sends the problem to the other loop
        second = topo.optimize(p, GREY)
        a, b = (r.info["compliance"] for r in (first, second))
        print(f"{size}: OC {a:.4f} in {first.info['iterations']}, MMA {b:.4f} in {second.info['iterations']}, {b / a - 1:+.1%}")


def arm(pitch=2.5, **options):
    box = topo.Box(160, 30, 30, pitch=pitch)
    p = topo.Problem(box, material=topo.materials["PLA"], **options)
    p.fix(box.faces("xmin"))
    p.preserve(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0, 0, 9.8), case="flight")
    p.force(box.faces("xmax"), total=(0, 20, 0), case="handling")
    return p


def light_arm():
    p = arm()
    p.limit_displacement(0.5, case="flight")
    p.limit_displacement(0.7, case="handling")
    return p


ARM = topo.OptimizationSettings(rmin=1.8, projection=True, continuation_interval=30)


def saved(p, r):
    """The design as solid cells, and its saved part on a grid twice as fine."""
    show = lambda d: ", ".join(
        f"{k} {c.get('deflection', np.nan):.3f}/{c.get('largest_displacement', np.nan):.3f}" for k, c in d["cases"].items()
    )
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = Path(folder) / "arm.stl"
        mesh = topo.export_part(p, r.density, path)
        fine = topo.summary(arm(1.25, volume_fraction=1.0), path)["design"]
    own = topo.summary(arm(volume_fraction=1.0), r.density)["design"]
    return f"{mesh.volume * 1.24e-3:.1f} g, deflection/largest displacement in mm as cells: {show(own)}, saved and 1.25 mm: {show(fine)}"


def cases(names=("worst case", "limits", "flight", "handling", "one case")):
    """Stiffest and lightest arm, and the arms for one load alone."""
    both = arm(volume_fraction=0.3)
    added = arm(volume_fraction=0.3)
    added.nodal_forces[:] = sum(added._load_cases.values())
    added._load_cases = {}
    runs = {"worst case": both, "one case": added, "limits": light_arm()}
    for name in ("flight", "handling"):
        runs[name] = arm(volume_fraction=0.3)
        runs[name]._load_cases = {name: runs[name]._load_cases[name]}
    for name in names:
        t = time.perf_counter()
        r = topo.optimize(runs[name], ARM)
        spent = time.perf_counter() - t
        print(f"{name}: {r.info['stop_reason']} in {r.info['iterations']} updates, {spent:.0f} s, volume "
              f"{r.info['volume_fraction']:.4f}, {r.info['connectivity']['components']} piece(s), {saved(runs[name], r)}", flush=True)


def light(numbers=range(40)):
    """Lightest designs of 40 random cantilevers, and their saved parts on a grid twice as fine. Half an hour."""
    rng = np.random.default_rng(11)
    for i in range(40):
        size = [int(rng.integers(*ends)) for ends in ((12, 25), (4, 9), (6, 13))]
        room, more = float(rng.choice([2.5, 4, 6, 10])), rng.integers(0, 2, 2)
        rmin, interval = float(rng.choice([1.5, 2.0])), int(rng.choice([15, 30]))
        if i not in numbers:
            continue

        def problem(pitch, **options):
            box = topo.Box(*size, pitch=pitch)
            p = topo.Problem(box, material=topo.Material(2000.0, 0.3), **options)
            p.fix(box.faces("xmin"))
            p.force(box.faces("xmax"), total=(0, 0, -10), case="down")
            if more[0]:
                p.force(box.faces("xmax"), total=(0, 8, 0), case="side")
            if more[1]:
                p.torque(box.faces("xmax"), (30, 0, 0), case="turn")
            return p

        p = problem(1.0)
        full = topo.summary(p, np.ones(p.domain.shape))["design"]["cases"]
        for name, case in full.items():
            p.limit_displacement(room * case["largest_displacement"], case=name)
        r = topo.optimize(p, topo.OptimizationSettings(rmin=rmin, projection=True, continuation_interval=interval, maxloop=900))
        with tempfile.TemporaryDirectory() as folder:
            topo.export_part(p, r.density, Path(folder) / "part.stl")
            fine = topo.summary(problem(0.5, volume_fraction=1.0), Path(folder) / "part.stl")["design"].get("cases", {})
        reached = max(li["value"] / li["at_most"] for li in r.info["limits"])
        moved = [fine.get(n, {}).get("largest_displacement", np.nan) / li["at_most"] for n, li in zip(full, r.info["limits"])]
        print(f"{i}: {size} cells, {len(full)} loads, {room:g} times the full part, {r.info['stop_reason']} in {r.info['iterations']}, "
              f"volume {r.info['volume_fraction']:.3f}, {reached:.4f} of the limit, saved part {max(moved):.3f}", flush=True)


def firm():
    """The same two arms if the optimizer sees the design itself instead of a slightly thinned copy."""
    usual, general.FIRM = general.FIRM, 0.5
    try:
        cases(("worst case", "limits"))
    finally:
        general.FIRM = usual


def beam():
    box = topo.Box(32, 10, 16)
    p = topo.Problem(box, volume_fraction=0.3)
    p.fix(box.faces("xmin"))
    end = np.zeros(box.shape, bool)
    end[4:6, -1, 6:10] = True
    p.force(box.faces("xmax", where=end), total=(0, 0, -1))
    return p


def bridge():
    box = topo.Box(36, 10, 14)
    p = topo.Problem(box, volume_fraction=0.2)
    for ends in (slice(0, 2), slice(-2, None)):
        foot = np.zeros(box.shape, bool)
        foot[:, ends, 0] = True
        p.fix(box.faces("zmin", where=foot))
    p.force(box.faces("zmax"), total=(0, 0, -1))
    return p


def table():
    box = topo.Box(20, 20, 16)
    p = topo.Problem(box, volume_fraction=0.15)
    p.fix(box.faces("zmin"))
    middle = np.zeros(box.shape, bool)
    middle[8:12, 8:12, -1] = True
    p.force(box.faces("zmax", where=middle), total=(1, 0, -1))
    return p


def thickness():
    """Share of the material that is thinner than asked, outside reserved cells, with and without the rule."""
    for make in (beam, bridge, table):
        plain = topo.optimize(make(), SHARP)
        for t in (2, 3, 4):
            p = make()
            p.min_thickness(t)
            r = topo.optimize(p, SHARP)
            reports = [topo.printability(p, d.density, thickness=t) for d in (plain, r)]
            shares = [x["thin_share"] - x["thin_reserved_share"] for x in reports]
            solid = [topo.evaluate(p, d.density)["binary"].get("compliance") or np.nan for d in (plain, r)]
            print(f"{make.__name__}, {t} cells: {shares[0]:.1%} before, {shares[1]:.1%} after, reserved "
                  f"{reports[1]['thin_reserved_share']:.1%}, compliance {plain.info['compliance']:.4g} and "
                  f"{r.info['compliance']:.4g}, solid {solid[0]:.4g} and {solid[1]:.4g}, {r.info['iterations']} updates, "
                  f"{r.info['stop_reason']}", flush=True)


def supports():
    """Supports of plain and self-supporting designs in every direction they are made for."""
    for make in (beam, bridge, table):
        plain = topo.optimize(make(), SHARP)
        for up in ("+z", "-z", "+x"):
            p = make()
            p.self_supporting(up)
            r = topo.optimize(p, SHARP)
            volumes = [topo.printability(p, d.density)["directions"][up]["support_cm3"] * 1000 for d in (plain, r)]
            solid = [topo.evaluate(p, d.density)["binary"]["compliance"] for d in (plain, r)]
            print(f"{make.__name__}, {up}: supports {volumes[0]:.0f} and {volumes[1]:.0f} cells, solid compliance "
                  f"{solid[0]:.4g} and {solid[1]:.4g} ({solid[1] / solid[0] - 1:+.0%}), {r.info['iterations']} updates")


def strut(width, angle, slenderness=5):
    """Largest stress in the middle of a slanted square bar under tension, over the mean stress."""
    a, length = np.deg2rad(angle), slenderness * width
    left = np.ceil(width * np.sin(a))
    size = [int(np.ceil(v)) + 3 for v in (length * np.cos(a) + left, length * np.sin(a) + width * np.cos(a))]

    def along_and_across(x, z):
        x, z = x - left, z - 1
        return x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)

    s, t = along_and_across(*np.meshgrid(*(np.arange(n) + 0.5 for n in size), indexing="ij"))
    section = (s > 0) & (s < length) & (t > 0) & (t < width)
    cells = np.repeat(section[None], width, 0)
    p = topo.Problem(topo.Grid(cells), volume_fraction=1.0, material=topo.Material(1.0, 0.3))
    _, x, z = np.indices(p.fixed_dofs.shape[:3])
    s, nodes = along_and_across(x, z)[0], incident_nodes(cells)
    p.fixed_dofs[nodes & (s < 0.7)] = True
    end = nodes & (s > length - 0.7)
    p.nodal_forces[end] = np.array([np.cos(a), 0, np.sin(a)]) / end.sum()
    values = topo.stress(p, cells.astype(float))[nodes & (abs(s - length / 2) < 0.8 * width)]
    return values.max() * width * section.sum() / length


def stress():
    """Plate with a hole, bent beam and slanted struts against the textbook."""
    for m in (3, 4, 5, 6, 8, 10, 16, 26):
        n = 5 * m
        y, x = np.mgrid[:n, :n] + 0.5
        p = topo.Problem(topo.Grid((np.hypot(x, y) > m)[..., None]), volume_fraction=1.0, material=topo.Material(1.0, 0.3))
        for axis in "xyz":
            p.fix(p.domain.faces(f"{axis}min"), axes=axis)
        p.force(p.domain.faces("xmax"), total=(n, 0, 0), preserve=False)
        top = topo.stress(p, p.domain.inside.astype(float)).max()
        print(f"hole, {m} cells per radius: {top:.3f}, {top / 3.14 - 1:+.0%} against 3.14")
    for h in (2, 4, 8, 16):
        length, b = 6 * h, max(2, h // 2)
        p = topo.Problem(topo.Box(length, b, h), volume_fraction=1.0, material=topo.Material(1.0, 0.0))
        p.fix(p.domain.faces("xmin"))
        p.force(p.domain.faces("xmax"), total=(0, 0, -1))
        read = topo.stress(p, np.ones(p.domain.shape))[:, 2 * h, -1].mean()
        print(f"beam, {h} cells high: {read / (6 * (length - 2 * h) / (b * h * h)) - 1:+.1%}")
    for angle in (0, 15, 30, 45):
        print(f"strut, {angle} degrees: " + ", ".join(f"{strut(w, angle):.2f} at {w} cells" for w in (2, 4, 6, 8, 12)))


def step():
    """Time and size of STEP files of a bracket, from coarse to fine."""
    for pitch in (4.0, 2.5, 1.5):
        box = topo.Box(120, 60, 60, pitch=pitch) if pitch != 2.5 else topo.Box(120, 60, 60, pitch=2.5)
        p = topo.Problem(box, volume_fraction=0.3)
        p.fix(box.faces("xmin"))
        p.force(box.faces("xmax"), total=(0, 0, -1), preserve=False)
        y, x, z = ((np.indices(box.shape) + 0.5) * pitch)
        # A gyroid-like body with a large surface stands in for a design.
        wave = sum(np.sin(a / 8) * np.cos(b / 8) for a, b in ((x, y), (y, z), (z, x)))
        design = np.clip(0.5 + 0.4 * wave, 0, 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "design.step"
            t = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mesh = topo.export_part(p, design, path)
            print(f"pitch {pitch}: mesh with {len(mesh.faces):,} triangles, {time.perf_counter() - t:.1f} s, {path.stat().st_size / 1e6:.0f} MB")


PARTS = {f.__name__: f for f in (optimizers, cases, firm, light, thickness, supports, stress, step)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", choices=[*PARTS, []], default=[])
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore", message="PyTopo3D 0.6.0")
    for name in parser.parse_args().parts or PARTS:
        print(f"\n{name}: {PARTS[name].__doc__}", flush=True)
        PARTS[name]()
