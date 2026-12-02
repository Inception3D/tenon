"""Load the CPU-capable o_voxel convert/io modules without GPU-only imports.

The upstream package eagerly imports ``postprocess`` from ``__init__``.  That
module initializes Triton and fails on CPU-only nodes even though flexible dual
grid creation itself calls the package's CPU extension.  Toolkit stages that
only need convert/io can use this narrow loader.
"""
import importlib
import importlib.machinery
import sys
import types

import torch  # Load libtorch before importing o_voxel._C.


def load_o_voxel_minimal():
    existing = sys.modules.get('o_voxel')
    if existing is not None and hasattr(existing, 'convert') and hasattr(existing, 'io'):
        return existing

    for name in list(sys.modules):
        if name == 'o_voxel' or name.startswith('o_voxel.'):
            del sys.modules[name]

    spec = importlib.machinery.PathFinder.find_spec('o_voxel')
    if spec is None or not spec.submodule_search_locations:
        raise ImportError('o_voxel package not found')
    package = types.ModuleType('o_voxel')
    package.__path__ = list(spec.submodule_search_locations)
    package.__package__ = 'o_voxel'
    package.__spec__ = spec
    sys.modules['o_voxel'] = package

    for child in ('_C', 'serialize', 'convert', 'io'):
        module = importlib.import_module(f'o_voxel.{child}')
        setattr(package, child, module)
    return package
