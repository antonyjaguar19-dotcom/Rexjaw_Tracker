"""RexJaw Tracker - matchmove workstation."""

__version__ = "0.1.0"


def native():
    """Return the compiled C++ maths core module (rexjaw._core).

    Raises ImportError with a build hint when the extension is missing.
    """
    try:
        from rexjaw import _core  # type: ignore[attr-defined]
    except ImportError as exc:  # pragma: no cover - depends on local build
        raise ImportError(
            "rexjaw._core is not built. Run: .venv\\Scripts\\python.exe tools\\build_core.py"
        ) from exc
    return _core


def show_fatal(title: str, text: str) -> None:
    """RexJaw cannot start: say why where it is seen, with or without a console.
    Needs nothing but Python (a missing package may be the reason)."""
    import os
    import sys

    if sys.stderr is not None:            # pythonw has no console
        print(f"{title}\n\n{text}", file=sys.stderr, flush=True)
    if os.name == "nt" and os.environ.get("QT_QPA_PLATFORM") != "offscreen" \
            and not os.environ.get("REXJAW_NO_DIALOGS"):
        import ctypes

        MB_ICONERROR = 0x10
        ctypes.windll.user32.MessageBoxW(None, text, title, MB_ICONERROR)
