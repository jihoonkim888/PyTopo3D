"""Hold the end of a bracket upright with a limit that PyTopo3D does not have built in."""

import numpy as np

import pytopo3d as topo

SPACE = topo.Box(60, 10, 30, pitch=2.5)  # mm


def bracket():
    problem = topo.Problem(SPACE, volume_fraction=0.35, material=topo.materials["aluminum 6061-T6"])
    problem.fix(SPACE.faces("xmin"))
    problem.force(SPACE.faces("xmax"), total=(0, 0, -200))
    return problem


def slope_of_the_end(problem):
    """Weights that turn the displacement of the nodes into the slope of the end, in mm per m."""
    height = np.arange(problem.fixed_dofs.shape[2]) * SPACE.pitch
    height = height - height.mean()
    weights = np.zeros(problem.fixed_dofs.shape)  # [y, x, z, component]
    weights[:, -1, :, 0] = height
    return 1000 * weights / (weights[..., 0] * height).sum()


def run():
    problem = bracket()
    weights = slope_of_the_end(problem)

    def tilt(state):
        slope = (weights * state.displacement()).sum()
        return slope**2, state.derivative(2 * slope * weights)

    settings = topo.OptimizationSettings(rmin=1.8)
    free = topo.optimize(problem, settings)
    problem.limit(tilt, 0.01, name="tilt")  # 0.1 mm per m, squared
    held = topo.optimize(problem, settings)
    print(f"compliance {free.info['compliance']:.2f} without the limit, {held.info['compliance']:.2f} with it")
    print(held.info["limits"])
    return free, held


if __name__ == "__main__":
    run()
