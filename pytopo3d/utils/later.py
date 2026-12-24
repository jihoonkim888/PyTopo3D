"""Libraries that take long to load and that few calls need."""

import importlib


class Later:
    """Stands for a module and loads it when one of its names is first used."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(importlib.import_module(self._module), name)
