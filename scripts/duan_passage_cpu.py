"""Load the optical CPU modules without initializing the project's neural stack."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def use_cpu_package():
    import ilm

    name = "ilm.visual_lm"
    if name in sys.modules:
        return
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(Path(ilm.__file__).parent / "visual_lm")]
    module = module_from_spec(spec)
    sys.modules[name] = module
    ilm.visual_lm = module
