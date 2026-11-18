"""Sphinx configuration for the AshDisperse documentation (Read the Docs:
.readthedocs.yaml at the repository root; locally: make -C docs html)."""
import os
import sys
from importlib.metadata import PackageNotFoundError, version

# the package from this checkout (Read the Docs installs it as well)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

project = "AshDisperse"
author = "Mark J. Woodhouse"
copyright = "2022-2026, Mark J. Woodhouse"
try:
    release = version("ashdisperse")
except PackageNotFoundError:
    release = "unknown"
version = release

extensions = [
    "myst_parser",                 # the pages are Markdown
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",         # Google-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinxarg.ext",               # the command line, from its argparse parser
    "sphinx_copybutton",
    "sphinx_rtd_theme",
]
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "undoc-members": False}
# numba compiles the package's jit classes and functions on import, which
# autodoc tolerates; plotting needs no display
os.environ.setdefault("MPLBACKEND", "Agg")

templates_path = ["_templates"]
exclude_patterns = ["_build"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = f"AshDisperse {release}"

napoleon_use_ivar = True       # "Attributes:" as fields, not duplicate entries


def _escape_bars(app, what, name, obj, options, lines):
    """The docstrings are written as plain text, where |x| is an absolute
    value, not an RST substitution: escape the bars (outside tables)."""
    for i, line in enumerate(lines):
        if "|" in line and not line.lstrip().startswith(("| ", "+")):
            lines[i] = line.replace("|", r"\|")


def setup(app):
    app.connect("autodoc-process-docstring", _escape_bars)
