"""Sphinx configuration."""
import datetime

from pyonized import __version__

project = "pyonized"
author = "Sean D. Lam, Dhanesh Krishnarao (DK)"
copyright = f"{datetime.datetime.now().year}, {author}"  # noqa: A001
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]
exclude_patterns = ["_build"]
html_theme = "alabaster"
