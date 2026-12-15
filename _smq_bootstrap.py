"""Resolve this checkout as a package for direct script launches."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def local_package(script):
    # A downloaded folder can contain spaces, dots or hyphens. Load its
    # __init__.py by filename, without searching or modifying the parent path.
    init = Path(script).resolve().with_name("__init__.py")
    name = "SMQLLM"
    loaded = sys.modules.get(name)
    if loaded is not None and getattr(loaded, "__file__", None) != str(init):
        # Leave another checkout alone when running inside an existing interpreter.
        name = f"_smq_{abs(hash(init))}"

    if name not in sys.modules:
        spec = spec_from_file_location(name, init)
        package = module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
        except BaseException:
            del sys.modules[name]
            raise
    return name
