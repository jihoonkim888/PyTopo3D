# Design for several loads, or as light as possible

A drone arm lifts in flight. On the ground somebody grips it and pushes it
sideways. The two never act together. Give each its own case, and the design is
made for the one that bends it more.

This guide designs that arm twice, first as stiff as 30% of the space allows
and then as light as two limits on the displacement allow. It needs 0.7.0 or
later.

## Name the loads

```python
import pytopo3d as topo

space = topo.Box(160, 30, 30, pitch=2.5)                     # mm
root, tip = space.faces("xmin"), space.faces("xmax")

def arm(**options):
    problem = topo.Problem(space, material=topo.materials["PLA"], **options)
    problem.fix(root)
    problem.preserve(root)
    problem.force(tip, total=(0, 0, 9.8), case="flight")     # newtons, about 1 kg of thrust
    problem.force(tip, total=(0, 20, 0), case="handling")    # our guess for a firm push
    return problem

problem = arm(volume_fraction=0.3)
topo.draw(problem).save("loads.png")
topo.draw(problem, case="flight").save("flight.png")
```

Both forces are static. A crash is an impact, which the solver does not know.

Forces with the same `case` act together. A load that always acts, such as the
weight of a motor, gets `case="all"` and joins every other case. If it also acts
alone, give it a case of its own as well. `topo.materials` holds typical values
of a few materials.

## As stiff as possible in the worst case

```python
settings = topo.OptimizationSettings(rmin=1.8, projection=True, continuation_interval=30)
result = topo.optimize(problem, settings)
for name, case in result.info["cases"].items():
    print(f"{name}: {case['deflection']:.2f} mm")
```

The deflection of a case is the mean displacement of the loaded points along the load. The
solver makes the largest deflection as small as possible. This arm ends at 0.31 mm in
flight and 0.39 mm in handling. The run takes 40 seconds on two cores of an AMD
Ryzen 7 7800X3D, one for each case.

What does it cost to leave the cases out? We saved five arms with `export_part`
and bent the files on a grid twice as fine. All hold 30% of the space except the
last.

| Design made for | Deflection in flight | Deflection in handling | Weight |
|---|---:|---:|---:|
| Flight alone | 0.18 mm | 3.24 mm | 53 g |
| Handling alone | 1.59 mm | 0.37 mm | 53 g |
| Both forces at once, as one case | 0.99 mm | 0.78 mm | 54 g |
| The worst of both cases | 0.31 mm | 0.37 mm | 53 g |
| Limits of 0.5 and 0.7 mm, see below | 0.49 mm | 0.67 mm | 36 g |

The third design is made for one slanted force that never acts. Two forces of
the same case add up to such a force, so keep loads that act at different
times apart.

`problem.combine_cases("sum")` minimizes the sum of the compliances instead,
with weights if you name them: `combine_cases("sum", flight=3, handling=1)`.

## As light as possible

Leave out `volume_fraction` and say how far the arm may move.

```python
light = arm()
light.limit_displacement(0.5, case="flight")                     # mm
light.limit_displacement(0.7, case="handling")
lightest = topo.optimize(light, settings)
for limit in lightest.info["limits"]:
    print(limit["name"], round(limit["value"], 3), "of", limit["at_most"])
print(lightest.summary())
```

No point of the lightest arm moves further than 0.5 and 0.7 mm. It fills 21% of
the space, and the run takes two minutes, or four on one core. If even the full part bends
too far, `optimize` says so before it starts. If the limits cannot be met later
on, it warns and `stop_reason` is `infeasible`.

`limit_displacement(0.5, where="load")` bounds the deflection instead. That takes half the
time and says less about other places, above all under a torque. A limit on
another place takes a surface, which then stays in the design:
`limit_displacement(0.2, where=face, direction="-z")`. Limits also work together
with a `volume_fraction`.

Keep `projection=True`. Give the space at least eight cells across its thinner
side. On coarser grids a saved part moved up to 14% further than its limit, see
[our tests](verification/general.md#light-designs-and-their-saved-parts). Small supports
change with the grid as well. A bracket held at four 6.6 mm bolt holes moved 13%
further on a 1.5 mm grid than on a 3 mm grid before we took any material away. Leave
room for that in the limit.

## Own weight and turning loads

```python
column = topo.Box(100, 100, 300, pitch=10)
problem = topo.Problem(column, volume_fraction=0.3, material=topo.materials["steel S235"])
problem.fix(column.faces("zmin"))
problem.force(column.faces("zmax"), total=(0, 0, -5000), case="load")
problem.torque(column.faces("zmax"), (0, 0, 2e6), case="wrench")   # N mm
problem.gravity("-z")                                             # acts in every case
result = topo.optimize(problem, topo.OptimizationSettings(maxloop=40))
```

`gravity` weighs the design itself and needs a density, which the materials of
`topo.materials` have. `torque` pushes every point of a surface around its
centroid. The picture shows it as a curved arrow.

## Check and save

```python
report = topo.evaluate(light, lightest)
print(report["flags"], [limit["met"] for limit in report["limits"]])
lightest.export_part("arm.stl")
print(lightest.summary("arm.stl"))
```

`evaluate` bends the design once more as solid cells, in every case, and adds
the flag `binary.limits` if a non-volume limit is broken by more than 2%.
Even a smaller excess can make `met` false. In that case the result fails
verification. `summary` does the
same for the saved file and tells its weight. To be sure, repeat the summary on a finer grid:

```python
space = topo.Box(160, 30, 30, pitch=1.25)
root, tip = space.faces("xmin"), space.faces("xmax")
print(topo.summary(arm(volume_fraction=1), "arm.stl"))
```

See [printing](printing.md) for thin walls and supports, [strength](strength.md)
for stress and [your own goals](own-goals.md) for anything else.
