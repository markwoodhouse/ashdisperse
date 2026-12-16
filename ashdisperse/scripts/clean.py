"""Remove AshDisperse's Python bytecode and numba caches, so that the next
run compiles cleanly (``ashdisperse_clean``, or ``python -m
ashdisperse.scripts.clean``):

- the compiled code (``ashdisperse.numba_cache``), in the user's cache
  folder or ``$NUMBA_CACHE_DIR``;
- the ``__pycache__`` folders of the package (.pyc, and the .nbi and .nbc
  files that versions up to 0.10.0 stored there);
- in a source checkout, those of ``tests/`` and the tests' bounds-checked
  numba cache (``.pytest_cache/numba``);
- numba's cache files (.nbi, .nbc) in ``$NUMBA_CACHE_DIR``, if it is set.

Restart any notebook kernel that has ashdisperse imported.
"""
import os
import pathlib
import shutil
import sys

from ..numba_cache import cache_folders

CACHE_SUFFIXES = (".pyc", ".pyo", ".nbi", ".nbc")


def cache_dirs() -> list[pathlib.Path]:
    """The folders whose caches clean() removes (those that exist)."""
    pkg = pathlib.Path(__file__).resolve().parents[1]
    dirs = [pkg]
    repo = pkg.parent
    if (repo / "pyproject.toml").is_file():          # a source checkout
        dirs += [repo / "tests", repo / ".pytest_cache" / "numba"]
    if os.environ.get("NUMBA_CACHE_DIR"):
        dirs.append(pathlib.Path(os.environ["NUMBA_CACHE_DIR"]))
    return [d for d in dirs if d.is_dir()]


def clean_dirs(dirs) -> tuple[int, list[str]]:
    """Remove the __pycache__ folders and the cache files (CACHE_SUFFIXES)
    under dirs; only those, so that a NUMBA_CACHE_DIR set to a shared folder
    loses nothing else.  Returns the number removed and the failures."""
    removed, failed = 0, []
    for d in dirs:
        for root, subdirs, files in os.walk(d, topdown=True):
            if pathlib.Path(root).name == "__pycache__":
                try:
                    shutil.rmtree(root)
                    removed += 1
                except OSError as e:
                    failed.append(f"{root}: {e}")
                subdirs[:] = []
                continue
            for f in files:
                if f.endswith(CACHE_SUFFIXES):
                    p = os.path.join(root, f)
                    try:
                        os.remove(p)
                        removed += 1
                    except OSError as e:
                        failed.append(f"{p}: {e}")
    return removed, failed


def clean_folders(folders) -> tuple[int, list[str]]:
    """Remove whole folders of compiled code (numba_cache.cache_folders)."""
    removed, failed = 0, []
    for d in folders:
        try:
            shutil.rmtree(d)
            removed += 1
        except OSError as e:
            failed.append(f"{d}: {e}")
    return removed, failed


def clean() -> int:
    folders = cache_folders()
    dirs = cache_dirs()
    removed, failed = (a + b for a, b in zip(clean_folders(folders), clean_dirs(dirs)))
    for d in folders + dirs:
        print(f"  cleaned {d}")
    for f in failed:
        print(f"  could not remove {f}", file=sys.stderr)
    print(f"Removed {removed} cache folders and files; the next import of ashdisperse "
          "recompiles (about a minute).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(clean())
