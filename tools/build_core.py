"""Build the C++ maths core and copy the extension into the rexjaw package.

Usage:  .venv\\Scripts\\python.exe tools\\build_core.py [--debug]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "core"
PKG = ROOT / "rexjaw"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    config = "Debug" if args.debug else "Release"

    import pybind11

    cmake = shutil.which("cmake", path=str(Path(sys.executable).parent)) or "cmake"
    run([
        cmake, "-S", str(ROOT), "-B", str(BUILD),
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        f"-DCMAKE_BUILD_TYPE={config}",
    ])
    run([cmake, "--build", str(BUILD), "--config", config, "--parallel"])

    built = [p for p in BUILD.rglob("_core*") if p.suffix in (".pyd", ".so")]
    if not built:
        print("build finished but no _core extension was found", file=sys.stderr)
        return 1
    newest = max(built, key=lambda p: p.stat().st_mtime)
    for old in PKG.glob("_core*"):
        if old.suffix in (".pyd", ".so"):
            old.unlink()
    shutil.copy2(newest, PKG / newest.name)
    print(f"installed {newest.name} -> {PKG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
