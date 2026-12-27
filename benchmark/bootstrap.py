"""The benchmark uses the current Python environment, not bundled solver binaries."""
import sys

if not __debug__:
    raise RuntimeError("Run without -O: the study relies on validation assertions.")
if sys.version_info < (3, 10):
    raise RuntimeError("Use Python 3.10 or later with a compatible CPLEX API.")
