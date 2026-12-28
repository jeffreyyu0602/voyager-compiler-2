"""Provision Cargo and libclang for isolated source builds."""

import importlib.util
import os
import shutil
from pathlib import Path

from setuptools import setup

if not shutil.which("cargo") or not shutil.which(os.getenv("RUSTC", "rustc")):
    from puccinialin import setup_rust

    os.environ.update(setup_rust())

# The build environment brings libclang as a wheel, where nothing looks for it.
if clang := importlib.util.find_spec("clang"):
    native = Path(clang.submodule_search_locations[0]) / "native"
    os.environ.setdefault("LIBCLANG_PATH", str(native))

setup()
