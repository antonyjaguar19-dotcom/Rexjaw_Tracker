"""python -m rexjaw"""


def run() -> int:
    try:
        from rexjaw.app import main
    except ImportError as exc:        # a package is missing or does not fit this Python
        from rexjaw import show_fatal

        show_fatal("RexJaw Tracker could not start",
                   f"A part RexJaw needs is missing:\n{exc}\n\n"
                   "Run setup_rexjaw.bat in the RexJaw folder to install everything again.")
        return 3
    return main()


# Guarded: frame-decoding worker processes re-import this module on Windows,
# and must not start a second copy of the app.
if __name__ == "__main__":
    raise SystemExit(run())
