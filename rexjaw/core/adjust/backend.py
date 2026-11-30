"""Finds the solver at run time.

The solver lives in ``rexjaw.core.solve`` (solver team). If it cannot be
imported (a broken build), the UI shows a friendly message instead of failing.
``set_solver_module`` / ``$REXJAW_SOLVER_MODULE`` select another module with
the same API (only for experiments; worker processes see the environment
variable, not ``set_solver_module``).
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import os
from types import ModuleType
from typing import Any

DEFAULT_SOLVER = "rexjaw.core.solve"
REQUIRED = ("SolveOptions", "solve")

_override: str | None = None


class SolverUnavailable(RuntimeError):
    """The solver module is missing or incomplete."""


def set_solver_module(name: str | None) -> None:
    """Use another solver module (tests). None restores the default."""
    global _override
    _override = name


def solver_module_name() -> str:
    return _override or os.environ.get("REXJAW_SOLVER_MODULE") or DEFAULT_SOLVER


def load_solver(name: str | None = None) -> ModuleType:
    """Import the solver module, or raise SolverUnavailable with a readable reason."""
    name = name or solver_module_name()
    try:
        mod = importlib.import_module(name)
    except ImportError as exc:
        raise SolverUnavailable(
            "The camera solver is not available in this build yet "
            f"({name} could not be loaded: {exc}).") from exc
    missing = [n for n in REQUIRED if not hasattr(mod, n)]
    if missing:
        raise SolverUnavailable(f"The solver module {name} is incomplete (missing {', '.join(missing)}).")
    return mod


def solver_available(name: str | None = None) -> bool:
    try:
        load_solver(name)
    except SolverUnavailable:
        return False
    return True


def make_options(mod: ModuleType, **kwargs: Any):
    """Build mod.SolveOptions from keyword arguments, dropping any it does not know.

    Keeps this code working if the solver team adds, renames or drops an
    optional field.
    """
    cls = mod.SolveOptions
    if dataclasses.is_dataclass(cls):
        known = {f.name for f in dataclasses.fields(cls)}
    else:
        try:
            params = inspect.signature(cls).parameters
            known = set(params) if not any(p.kind == p.VAR_KEYWORD for p in params.values()) else set(kwargs)
        except (TypeError, ValueError):
            known = set(kwargs)
    return cls(**{k: v for k, v in kwargs.items() if k in known})
