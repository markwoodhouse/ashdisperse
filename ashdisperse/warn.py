"""AshDisperse's warnings: their base class, and how they are issued and shown.

Each warning is attributed to the first caller outside the package, so that
Python shows the user's own line (``result = ad.solve(params, met)``) rather
than the package's internals.  On the command line they are shown as a plain
``AshDisperse warning: ...`` line (``plain_warnings``).
"""
from __future__ import annotations

import contextlib
import os
import sys
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


class AshDisperseWarning(UserWarning):
    """Base class of the warnings AshDisperse issues: filter them all with
    ``warnings.simplefilter("ignore", ashdisperse.AshDisperseWarning)``."""


_SKIP_FILE_PREFIXES = sys.version_info >= (3, 12)


def warn(message: str, category: type[Warning] = AshDisperseWarning) -> None:
    """Issue a warning attributed to the first caller outside the package."""
    if _SKIP_FILE_PREFIXES:
        warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_DIR,))
    else:
        warnings.warn(message, category, stacklevel=_outside_stacklevel())


def _outside_stacklevel() -> int:
    """The stacklevel, for a warnings.warn call in warn, of the first frame
    outside the package (Python 3.11).  warnings.warn does not count
    importlib's frames, so neither does this."""
    level, frame = 1, sys._getframe(2)
    while frame is not None:
        filename = frame.f_code.co_filename
        if not ("importlib" in filename and "_bootstrap" in filename):
            level += 1
            if not filename.startswith(_PACKAGE_DIR):
                break
        frame = frame.f_back
    return level


@contextlib.contextmanager
def plain_warnings():
    """Within the block, show AshDisperse's warnings as
    ``AshDisperse warning: message``, without the file, line and source line
    that Python shows; other warnings are shown as usual.  Warnings that are
    recorded (``warnings.catch_warnings(record=True)``, pytest) are not
    affected."""
    formatwarning = warnings.formatwarning

    def plain(message, category, filename, lineno, line=None):
        if issubclass(category, AshDisperseWarning):
            return f"AshDisperse warning: {message}\n"
        return formatwarning(message, category, filename, lineno, line)

    warnings.formatwarning = plain
    try:
        yield
    finally:
        warnings.formatwarning = formatwarning
