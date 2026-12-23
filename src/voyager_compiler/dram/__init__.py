"""A DRAMSim3 configuration's peak bandwidth.

``DramSystem`` reads one DRAMSim3 ``.ini`` (see ``configs/``) through the C
shim ``build.sh`` compiles.  The estimator (``backend/voyager/estimator``)
runs the DMAs through the same shim.
"""

import ctypes
import os
import re
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIBRARY = os.path.join(_HERE, "build", "libvoyager_dramsim3.so")

# vds_config's output order (shim.cc).
_CONFIG_FIELDS = (
    "period_bytes",
    "tck",
    "request_bytes",
    "channels",
    "ranks",
    "trefi",
    "trfc",
    "burst_cycle",
    "act_energy",
    "read_energy",
    "write_energy",
    "ref_energy",
    "refb_energy",
    "act_stb_energy",
    "pre_stb_energy",
    "sref_energy",
)

_lib = None


def _load():
    """The shim library, loaded once.

    Raises:
        FileNotFoundError: If ``build.sh`` has not been run.
    """
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(_LIBRARY):
        raise FileNotFoundError(
            f"{_LIBRARY} is missing: run {os.path.join(_HERE, 'build.sh')}"
        )
    lib = ctypes.CDLL(_LIBRARY)
    lib.vds_open.restype = ctypes.c_void_p
    lib.vds_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.vds_close.argtypes = [ctypes.c_void_p]
    lib.vds_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    _lib = lib
    return lib


class _Handle:
    """One open DRAMSim3 memory system, closed on exit."""

    def __init__(self, config_file: str, output_dir: str):
        self.lib = _load()
        self.ptr = self.lib.vds_open(config_file.encode(), output_dir.encode())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.vds_close(self.ptr)

    def config(self) -> dict:
        out = (ctypes.c_double * len(_CONFIG_FIELDS))()
        self.lib.vds_config(self.ptr, out)
        return dict(zip(_CONFIG_FIELDS, out))


class DramSystem:
    """A DRAMSim3 configuration.

    Args:
        config_file: A DRAMSim3 ``.ini``; it must set ``tREFI``.
    """

    def __init__(self, config_file: str):
        with open(config_file) as f:
            text = f.read()
        if not re.search(r"^\s*tREFI\s*=", text, re.MULTILINE):
            raise ValueError(f"{config_file} does not set tREFI")
        with tempfile.TemporaryDirectory(prefix="voyager_dramsim3_") as output:
            with _Handle(os.path.abspath(config_file), output) as handle:
                self._config = handle.config()

    @property
    def peak_gbps(self) -> float:
        """Peak data bandwidth: one request per burst on every channel."""
        c = self._config
        burst_ns = c["burst_cycle"] * c["tck"]
        return int(c["channels"]) * int(c["request_bytes"]) / burst_ns
