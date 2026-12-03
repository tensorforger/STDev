"""
Loading of research run files (`research/<phase>/runs/run_<ID>.py`): each file defines exactly one concrete class that
implements the phase interface (`research/<phase>/interface.py`, imported by the run as `from interface import ...`).
"""

import importlib.util
import inspect
import sys
from pathlib import Path


def load_run(run_path: Path) -> object:
    """
    Imports the run file with its phase directory on `sys.path` and instantiates its single concrete run class.
    """
    run_path = run_path.resolve()
    phase_directory = run_path.parent.parent
    if str(phase_directory) not in sys.path:
        sys.path.insert(0, str(phase_directory))
    spec = importlib.util.spec_from_file_location(run_path.stem, run_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[run_path.stem] = module
    spec.loader.exec_module(module)
    run_classes = [
        member
        for _, member in inspect.getmembers(module, inspect.isclass)
        if member.__module__ == module.__name__
        and not inspect.isabstract(member)
        and callable(getattr(member, "train", None))
        and callable(getattr(member, "get_name", None))
    ]
    if len(run_classes) != 1:
        raise RuntimeError(f"Expected one run class in {run_path}, found {run_classes}")
    run = run_classes[0]()
    if run.get_name() != run_path.stem:
        raise RuntimeError(f"get_name() returned {run.get_name()!r}, expected {run_path.stem!r}")
    return run


def phase_of(run_path: Path) -> str:
    """
    returns:
        phase directory name of a run file, e.g. "ar03_flux2"
    """
    return run_path.resolve().parent.parent.name
