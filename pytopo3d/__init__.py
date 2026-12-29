"""Import as `import pytopo3d as topo`. Optional CAD bindings load on demand."""

from .acceleration import ExecutionRecord, SolverSettings
from .benchmarks import benchmark, benchmarks
from .core.optimizer import top3d
from .core.feasibility import preflight
from .core.preservation import resolve_solid_mask
from .core.quality import assess_design, inspect_stl, verification_summary
from .drawing import Drawing, draw
from .finish import export_part, stress, summary
from .geometry import Box, Grid, Surface, load_stl
from .materials import materials
from .printing import printability
from .problem import Material, Problem
from .solid import SolidDesign, solid_design
from .research import (
    EvaluationReport,
    OptimizationSettings,
    Result,
    batch,
    compare,
    evaluate,
    export_stl,
    optimize,
)
from .utils.optional import show_config
from .utils.export import voxel_to_stl
from .utils.import_design_space import stl_to_design_space
from .verification import mesh_study


def load_step(path, *, pitch, unit="mm"):
    """Load STEP geometry with the optional CAD dependencies."""
    from .cad import load_step as read

    return read(path, pitch=pitch, unit=unit)


def from_cad(shape, *, pitch, unit="mm"):
    """Voxelize a supported Open CASCADE solid."""
    from .cad import from_cad as convert

    return convert(shape, pitch=pitch, unit=unit)


__all__ = [
    "Box",
    "Drawing",
    "EvaluationReport",
    "ExecutionRecord",
    "Grid",
    "Material",
    "OptimizationSettings",
    "Problem",
    "Result",
    "SolverSettings",
    "SolidDesign",
    "Surface",
    "assess_design",
    "batch",
    "benchmark",
    "benchmarks",
    "compare",
    "draw",
    "evaluate",
    "export_part",
    "export_stl",
    "from_cad",
    "inspect_stl",
    "load_step",
    "load_stl",
    "materials",
    "mesh_study",
    "optimize",
    "preflight",
    "printability",
    "resolve_solid_mask",
    "stl_to_design_space",
    "stress",
    "show_config",
    "solid_design",
    "summary",
    "top3d",
    "verification_summary",
    "voxel_to_stl",
]
