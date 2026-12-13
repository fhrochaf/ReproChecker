"""ReproChecker: agentic pipeline that assesses whether research methods can potentially be reproduced from their shared code and data."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("reprochecker")
except PackageNotFoundError:  # not installed, e.g. a raw source checkout
    __version__ = "unknown"
