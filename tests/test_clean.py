"""Tests of ashdisperse_clean (ashdisperse.scripts.clean), on a scratch
folder only: the real caches are left alone."""
import os

from ashdisperse.numba_cache import cache_folders
from ashdisperse.scripts.clean import cache_dirs, clean_dirs, clean_folders


def test_clean_removes_only_caches(tmp_path, monkeypatch):
    (tmp_path / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "pkg" / "__pycache__" / "m.cpython-312.pyc").write_text("")
    (tmp_path / "pkg" / "m.py").write_text("")
    shared = tmp_path / "numba"                     # a NUMBA_CACHE_DIR with other files in it
    (shared / "sub").mkdir(parents=True)
    for f in ("f-1.py312.nbi", "f-1.py312.1.nbc", "sub/g.nbc", "keep.txt"):
        (shared / f).write_text("")
    removed, failed = clean_dirs([tmp_path / "pkg", shared])
    assert failed == [] and removed == 4
    left = sorted(os.path.relpath(os.path.join(r, f), tmp_path) for r, _, fs in os.walk(tmp_path) for f in fs)
    assert left == ["numba/keep.txt", "pkg/m.py"]
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(shared))
    assert shared in cache_dirs()


def test_clean_removes_compiled_code_folders(tmp_path):
    for d in ("ashdisperse-0123456789abcdef", "ashdisperse-fedcba9876543210"):
        (tmp_path / d / "core").mkdir(parents=True)
        (tmp_path / d / "core" / "f.nbi").write_text("")
    (tmp_path / "kernels-2745740bcc98b627.cubin").write_text("")        # the Fortran code's
    assert clean_folders(cache_folders(tmp_path)) == (2, [])
    assert os.listdir(tmp_path) == ["kernels-2745740bcc98b627.cubin"]
