"""Build Voyager's Rust schedule timer for ctypes."""

import os
import shutil
import subprocess

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError


class BuildRust(build_ext):
    def build_extension(self, ext):
        rustc = os.environ.get("RUSTC", "rustc")
        env = os.environ.copy()
        if shutil.which(rustc) is None:
            if "RUSTC" in env:
                raise CompileError(
                    f"RUSTC points to a missing compiler: {rustc!r}"
                )
            try:
                from puccinialin import setup_rust
            except ImportError as exc:
                raise CompileError(
                    "Use pip with build isolation to provision Rust, "
                    "or set RUSTC to an installed compiler."
                ) from exc
            env.update(setup_rust())
        output = self.get_ext_fullpath(ext.name)
        self.mkpath(os.path.dirname(output))
        subprocess.run(
            [
                rustc,
                "--edition=2021",
                "--crate-type=cdylib",
                "-O",
                "-Cpanic=unwind",
                "-Cstrip=debuginfo",
                ext.sources[0],
                "-o",
                output,
            ],
            env=env,
            check=True,
        )


setup(
    ext_modules=[
        Extension(
            "voyager_compiler.backend.voyager.cost._schedule",
            ["src/voyager_compiler/backend/voyager/cost/schedule.rs"],
        )
    ],
    cmdclass={"build_ext": BuildRust},
)
