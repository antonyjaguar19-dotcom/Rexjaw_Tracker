from rexjaw.app import main

# Guarded: frame-decoding worker processes re-import this module on Windows,
# and must not start a second copy of the app.
if __name__ == "__main__":
    raise SystemExit(main())
