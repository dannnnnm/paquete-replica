"""Where everything the miner downloads gets written.

A full pass over a CSV writes log zips and artifacts for every run it keeps, so
the tree grows to gigabytes fast. Every path under it is derived from one root
so the whole thing -- the per-repo directories and `extractor.log` alike -- can
be pointed at another drive with `--output`.

The root is set once, from `main`, before any repo is processed. Modules must
therefore ask for their paths when they need them rather than caching anything
at import time; `extractor_logger` is the one module that can't, which is why
its file handler is attached by an explicit `configure()` call.
"""
import os

DEFAULT_OUTPUT_DIR = "output"

_root = DEFAULT_OUTPUT_DIR


def set_root(path):
    """Point the output tree at `path`. Returns the root actually used."""
    global _root
    _root = os.path.expanduser(path) if path else DEFAULT_OUTPUT_DIR
    return _root


def root():
    return _root


def repo_dir(owner, repo_name):
    return os.path.join(_root, owner, repo_name)
