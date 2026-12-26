"""One arm for two loads that never act together, and the same loads mistaken for one."""

import pytopo3d as topo

SPACE = topo.Box(160, 30, 30, pitch=5)  # mm. Use pitch=2.5 for a usable part
LOADS = {"flight": (0, 0, 9.8), "handling": (0, 20, 0)}  # newtons, a motor and a push by hand


def arm(separate):
    problem = topo.Problem(SPACE, volume_fraction=0.5, material=topo.materials["PLA"])
    problem.fix(SPACE.faces("xmin"))
    problem.preserve(SPACE.faces("xmin"))
    for name, total in LOADS.items():
        problem.force(SPACE.faces("xmax"), total=total, case=name if separate else None)
    return problem


def run():
    settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)
    cases, together = arm(True), arm(False)
    designs = {"own cases": topo.optimize(cases, settings), "one case": topo.optimize(together, settings)}
    deflections = {}
    print(f"{'made for':12}" + "".join(f"{name:>12}" for name in LOADS))
    for name, design in designs.items():
        # Bend both designs under each load alone.
        found = topo.summary(cases, design.density)["design"]["cases"]
        deflections[name] = {case: values["deflection"] for case, values in found.items()}
        print(f"{name:12}" + "".join(f"{value:9.2f} mm" for value in deflections[name].values()))
    return designs, deflections


if __name__ == "__main__":
    run()
