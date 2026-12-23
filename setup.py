"""Provision Cargo for isolated source builds without a system toolchain."""

import os
import shutil

from setuptools import setup

if not shutil.which("cargo") or not shutil.which(os.getenv("RUSTC", "rustc")):
    from puccinialin import setup_rust

    os.environ.update(setup_rust())

setup()
