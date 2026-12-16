"""Tests of ashdisperse.numba_cache: the compiled code is reused by later
processes, replaced when the code changes, and limited in size."""
import ast
import os
import pathlib
import subprocess
import sys
import time

import numba
from numba.core.dispatcher import Dispatcher

import ashdisperse
from ashdisperse import numba_cache

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_later_processes_compile_nothing():
    # importing, setting up and solving, with each vertical solver
    code = """
from numba.core import event
rec = event.RecordingListener()
event.register("numba:compile", rec)
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "tests")
import ashdisperse as ad
from test_solver import _params, _uniform_met
for banded in (True, False):
    p = _params(); p.solver.banded = banded
    ad.solve(p, _uniform_met())
print("compiled", sorted({str(e.data["dispatcher"]) for _, e in rec.buffer}))
"""
    env = dict(os.environ, PYTHONPATH=str(REPO))
    for _ in range(2):      # the first may compile
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "compiled []"


def test_key_follows_the_compiled_code(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    solver, plot = tmp_path / "sub" / "solver.py", tmp_path / "plot.py"
    solver.write_text("from numba import njit\n")
    plot.write_text("import matplotlib\n")
    monkeypatch.setattr(numba_cache, "PACKAGE", tmp_path)
    assert numba_cache.compiled_sources() == [solver]
    key = numba_cache.cache_key()
    plot.write_text("import matplotlib as mpl\n")
    os.utime(solver)                                        # same contents
    assert numba_cache.cache_key() == key
    monkeypatch.setattr(numba.config, "BOUNDSCHECK", 0 if numba.config.BOUNDSCHECK else 1)
    other = numba_cache.cache_key()
    assert other != key
    solver.write_text("from numba import njit, prange\n")
    assert numba_cache.cache_key() not in (key, other)


def test_compiled_functions_use_only_sources_in_the_key():
    # A value that a compiled function takes from a module that is not in the
    # key could change without a recompile.
    sources = set(numba_cache.compiled_sources())
    package = numba_cache.PACKAGE
    assert {package / "solver" / "solver.py", package / "core" / "banded.py"} <= sources

    def source(node, f):
        """The file a "from ... import" of the module f reads."""
        if node.level:
            base = f.parents[node.level - 1].joinpath(*(node.module or "").split("."))
        elif (node.module or "").split(".")[0] == "ashdisperse":
            base = package.joinpath(*node.module.split(".")[1:])
        else:
            return None
        return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")

    for f in sources:
        module = sys.modules.get(".".join(("ashdisperse", *f.relative_to(package).with_suffix("").parts)))
        if module is None:
            continue
        used = set()
        for value in vars(module).values():
            if isinstance(value, Dispatcher) and value.py_func.__module__ == module.__name__:
                used.update(value.py_func.__code__.co_names)
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and source(node, f) not in sources | {None}:
                for a in node.names:
                    name = a.asname or a.name
                    # (functions and classes have files of their own)
                    assert name not in used or hasattr(getattr(module, name), "__module__"), (f, name)


def test_prune_keeps_the_last_used(tmp_path):
    now = time.time()
    folders = [tmp_path / f"ashdisperse-{i:016x}" for i in range(6)]
    for i, d in enumerate(folders):                         # 0 the last used
        (d / "core").mkdir(parents=True)
        (d / "core" / "f.nbc").write_text("")
        os.utime(d, (now - 1e5 * (i + 1),) * 2)
    others = [tmp_path / "kernels-2745740bcc98b627.cubin", tmp_path / "ashdisperse-notes"]
    others[0].write_text("")
    others[1].mkdir()
    assert numba_cache.cache_folders(tmp_path) == folders
    used = folders[4]
    numba_cache.prune(used, keep=3)
    assert numba_cache.cache_folders(tmp_path) == [folders[0], folders[1], used]
    os.utime(folders[1])                                    # used a moment ago: kept
    numba_cache.prune(used, keep=1)
    assert numba_cache.cache_folders(tmp_path) == [folders[1], used]
    assert all(f.exists() for f in others)
    assert numba_cache.cache_folders(tmp_path / "none") == []


def test_cache_base(tmp_path, monkeypatch):
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path))
    assert numba_cache.cache_base() == tmp_path
    monkeypatch.setattr(numba.config, "CACHE_DIR", "")
    assert numba_cache.cache_base().name == "ashdisperse"
    assert pathlib.Path(ashdisperse.__file__).parent not in numba_cache.cache_base().parents


def test_unusable_folder_leaves_numba_alone(tmp_path, monkeypatch):
    from numba.core.caching import CacheImpl
    before = list(CacheImpl._locator_classes)
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "file"))
    assert numba_cache.install() is None
    assert CacheImpl._locator_classes == before
