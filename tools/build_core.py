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

    built = [p for p in BUILD.rglob("_*") if p.suffix in (".pyd", ".so")]
    if not built:
        print("build finished but no extension module was found", file=sys.stderr)
        return 1
    by_module: dict[str, Path] = {}
    for p in built:
        mod = p.name.split(".")[0]
        if mod not in by_module or p.stat().st_mtime > by_module[mod].stat().st_mtime:
            by_module[mod] = p
    for mod, src in sorted(by_module.items()):
        for old in PKG.glob(f"{mod}.*"):
            if old.suffix in (".pyd", ".so"):
                old.unlink()
        shutil.copy2(src, PKG / src.name)
        print(f"installed {src.name} -> {PKG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
