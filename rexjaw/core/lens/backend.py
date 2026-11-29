"""Which implementation evaluates the distortion models.

``REXJAW_LENS_BACKEND`` selects it:

* ``ldpk``   - Science-D-Visions' LDPK model classes wrapped in rexjaw._lens
  (only when LDPK was vendored into third_party/ldpk and built; see
  docs/THIRD_PARTY.md). Default when present.
* ``native`` - our own implementation: the C++ module rexjaw._lens, or NumPy
  when the module is missing. Default otherwise.
* ``numpy``  - force the NumPy implementation (tests and debugging).

An unavailable choice falls back to the next one with a single log warning.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("rexjaw.lens")

_cpp_mod = None
_cpp_tried = False
_warned: set[str] = set()


def cpp_module():
    """rexjaw._lens if it was built, else None."""
    global _cpp_mod, _cpp_tried
    if not _cpp_tried:
        _cpp_tried = True
        try:
            from rexjaw import _lens  # type: ignore[attr-defined]

            _cpp_mod = _lens
        except ImportError:
            _cpp_mod = None
    return _cpp_mod


def ldpk_available() -> bool:
    mod = cpp_module()
    return bool(mod is not None and getattr(mod, "HAS_LDPK", False))


def available() -> list[str]:
    out = []
    if ldpk_available():
        out.append("ldpk")
    out.append("native")
    out.append("numpy")
    return out


def active() -> str:
    """'ldpk', 'cpp' or 'numpy': what actually runs."""
    want = os.environ.get("REXJAW_LENS_BACKEND", "").strip().lower()
    if want == "numpy":
        return "numpy"
    if want in ("", "ldpk") and ldpk_available():
        return "ldpk"
    if want == "ldpk" and "ldpk" not in _warned:
        _warned.add("ldpk")
        log.warning("REXJAW_LENS_BACKEND=ldpk but LDPK is not built in; using the native models")
    if want not in ("", "ldpk", "native", "numpy") and want not in _warned:
        _warned.add(want)
        log.warning("Unknown REXJAW_LENS_BACKEND=%r; using the native models", want)
    return "cpp" if cpp_module() is not None else "numpy"
