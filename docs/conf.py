"""Sphinx configuration for GeneRhythm ReadTheDocs documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "GeneRhythm"
copyright = "2026, GeneRhythm Authors"
author = "GeneRhythm Team"
release = "2.6.1"

extensions = [
    "myst_parser",
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "tasklist",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# Do not execute heavy single-cell/GPU notebooks on ReadTheDocs builders
nbsphinx_execute = "never"
nbsphinx_allow_errors = True

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": False,
    "titles_only": False,
}

autodoc_mock_imports = [
    "torch",
    "scanpy",
    "anndata",
    "igraph",
    "leidenalg",
    "moscot",
    "lifelines",
    "pywt",
    "h5py",
]
