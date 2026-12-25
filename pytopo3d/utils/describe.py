"""Tell two functions apart by what they do, also if they have the same name."""

import functools
import hashlib
import re
import types

import numpy as np

DEEP = 12  # objects inside each other


def describe(value, inside=()):
    """Text that is equal for equal values. A function counts with its code and all that it uses."""
    if id(value) in inside or len(inside) > DEEP:
        return "..."
    inside = (*inside, id(value))

    def inner(*parts):
        return f"{type(value).__qualname__}({', '.join(describe(part, inside) for part in parts)})"

    if isinstance(value, np.ndarray):
        return f"{value.shape} {value.dtype} {hashlib.sha256(value.tobytes()).hexdigest()}"
    if isinstance(value, (list, tuple)):
        return inner(*value)
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__qualname__}{sorted(describe(part, inside) for part in value)}"
    if isinstance(value, dict):
        return inner(*(part for pair in value.items() for part in pair))
    if isinstance(value, functools.partial):
        return inner(value.func, value.args, value.keywords)
    if isinstance(value, types.MethodType):
        return inner(value.__func__, value.__self__)
    if isinstance(value, types.CodeType):
        return inner(value.co_code, value.co_names, value.co_consts)
    if isinstance(value, types.FunctionType):
        held = [cell.cell_contents for cell in value.__closure__ or () if cell != types.CellType()]
        used = [value.__globals__[name] for name in value.__code__.co_names if name in value.__globals__]
        return inner(value.__qualname__, value.__code__, value.__defaults__, value.__kwdefaults__, held, used)
    if isinstance(value, (type, types.ModuleType, types.BuiltinFunctionType)):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', value.__name__)}"
    if hasattr(value, "__dict__"):
        way = getattr(type(value), "__call__", None)
        return inner(way if isinstance(way, types.FunctionType) else None, vars(value))
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))
