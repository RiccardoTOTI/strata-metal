"""Open Model Kit (OMK) entry point and packaging wrapper for Strata Metal."""

from __future__ import annotations

from importlib import metadata

try:
    __version__ = metadata.version("strata-metal")
except metadata.PackageNotFoundError:
    __version__ = "0.2.32.1"
