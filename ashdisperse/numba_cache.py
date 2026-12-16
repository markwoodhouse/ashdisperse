# -*- coding: utf-8 -*-
"""Where numba keeps the compiled code of this package, and how much.

Compiling takes about a minute, so numba stores the result.  By itself it
would write next to the modules (``__pycache__``), and:

- it compares a function only with the file it is in.  After a change to
  ``core/banded.py`` the stored ``solver/solver.py`` functions, which contain
  compiled copies of it, would still be used;
- it never deletes the code of older versions;
- the files it leaves there after the package is uninstalled make Python
  find an empty ``ashdisperse``.

Here all of it goes into one folder per version of the compiled code,
``ashdisperse-<key>`` in cache_base().  The key is a hash of the modules that
use numba, the versions of Python, numba and its libraries, and the numba
settings that change the code.  Only the last used KEEP folders are
kept, of about 25 MB each; nothing else in cache_base() is touched (the
Fortran code's GPU kernels may be there too).

A module that does not mention numba is not part of the key, so that editing
it compiles nothing.  Constants that compiled functions use must therefore be
defined in modules that do.
"""
import hashlib
import os
import pathlib
import re
import shutil
import sys
import time

import llvmlite
import numba
import numpy
import scipy

PACKAGE = pathlib.Path(__file__).resolve().parent

#: Versions of the compiled code kept (the last used ones).
KEEP = 4
#: A folder used in the last RECENT seconds is not deleted: another process
#: may be writing to it.  (One that needs a deleted folder later makes it
#: again, and compiles again.)
RECENT = 600.0

# numba settings that change the compiled code (numba itself looks at the CPU)
_SETTINGS = ("BOUNDSCHECK", "DEBUGINFO_DEFAULT", "LOOP_VECTORIZE", "OPT", "SLP_VECTORIZE", "USING_SVML")

_FOLDER = re.compile(r"ashdisperse-[0-9a-f]{16}")


def compiled_sources() -> list[pathlib.Path]:
    """The modules of the package that use numba."""
    return [f for f in sorted(PACKAGE.rglob("*.py")) if b"numba" in f.read_bytes()]


def cache_key() -> str:
    h = hashlib.sha256()
    for item in (sys.version, numba.__version__, llvmlite.__version__, numpy.__version__, scipy.__version__,
                 *(f"{s}={getattr(numba.config, s, None)}" for s in _SETTINGS)):
        h.update(item.encode() + b"\0")
    for f in compiled_sources():
        h.update(f.relative_to(PACKAGE).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def cache_base() -> pathlib.Path:
    """The folder that holds the caches: $NUMBA_CACHE_DIR if it is set, else
    the user's cache folder (~/.cache/ashdisperse on Linux)."""
    if numba.config.CACHE_DIR:
        return pathlib.Path(numba.config.CACHE_DIR)
    home = pathlib.Path.home()
    if sys.platform == "win32":
        return pathlib.Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local") / "ashdisperse"
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "ashdisperse"
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / "ashdisperse"


def cache_folders(base: pathlib.Path | None = None) -> list[pathlib.Path]:
    """The caches in base (cache_base()), the last used first."""
    base = cache_base() if base is None else base
    try:
        found = [(f.stat().st_mtime, f) for f in base.iterdir() if _FOLDER.fullmatch(f.name) and f.is_dir()]
    except OSError:
        return []
    return [f for _, f in sorted(found, reverse=True)]


def prune(folder: pathlib.Path, keep: int = KEEP) -> None:
    """Delete all but the keep last used caches next to folder, the one in use."""
    now = time.time()
    others = [f for f in cache_folders(folder.parent) if f != folder]
    for f in others[max(keep - 1, 0):]:
        try:
            if now - f.stat().st_mtime > RECENT:
                shutil.rmtree(f)
        except OSError:
            pass        # in use, or already deleted by another process


def install() -> pathlib.Path | None:
    """Make numba store this package's compiled code in its cache folder;
    called when the package is imported, before anything is compiled.
    Returns the folder, or None if it cannot be used: numba then stores the
    code in its usual places."""
    try:
        from numba.core.caching import CacheImpl, _CacheLocator
        locators = CacheImpl._locator_classes
        folder = cache_base() / f"ashdisperse-{cache_key()}"
        folder.mkdir(parents=True, exist_ok=True)
        os.utime(folder)            # the time of its last use
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    prune(folder)

    class PackageCacheLocator(_CacheLocator):
        """numba's "where is the cache of this function", for this package."""

        def __init__(self, py_func, py_file):
            self._lineno = py_func.__code__.co_firstlineno
            self._path = folder / pathlib.Path(py_file).resolve().relative_to(PACKAGE).with_suffix("")

        def get_cache_path(self):
            return str(self._path)

        def get_source_stamp(self):
            return folder.name

        def get_disambiguator(self):
            return str(self._lineno)

        @classmethod
        def from_function(cls, py_func, py_file):
            try:
                self = cls(py_func, py_file)
                self.ensure_cache_path()
            except (OSError, ValueError):
                return None         # not a file of this package, or not writable
            return self

    CacheImpl._locator_classes = [PackageCacheLocator, *locators]
    return folder
