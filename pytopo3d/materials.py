"""Typical values of a few materials in MPa. A problem in cm or m converts them.

They serve a first estimate. Take the data sheet of your own material before you build.
"""

from types import MappingProxyType

from .problem import Material

materials = MappingProxyType({
    # UltiMaker data sheets, version 3.006: printed bars pulled along the layers,
    # ISO 527, yield. Between layers a print holds less. Poisson's ratio is an assumption.
    "PLA": Material(2346.5, 0.35, density=1.24, strength=49.5, unit="mm"),
    "ABS": Material(1681.5, 0.35, density=1.10, strength=39.0, unit="mm"),
    # ASM data sheets, typical values at room temperature, yield.
    "aluminum 6061-T6": Material(68900.0, 0.33, density=2.70, strength=276.0, unit="mm"),
    "titanium Ti-6Al-4V": Material(113800.0, 0.342, density=4.43, strength=880.0, unit="mm"),
    # EN 1993-1-1, nominal yield strength up to 40 mm.
    "steel S235": Material(210000.0, 0.3, density=7.85, strength=235.0, unit="mm"),
})
