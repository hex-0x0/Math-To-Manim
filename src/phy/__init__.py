"""phy: verified physics visuals for learning."""

from importlib.metadata import PackageNotFoundError, version as _version

try:  # one version for the whole repo: [project] version in pyproject.toml
    __version__ = _version("math-to-manim")
except PackageNotFoundError:  # running from a checkout that was never installed
    __version__ = "0+unknown"
