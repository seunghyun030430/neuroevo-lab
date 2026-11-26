"""Collect lightweight provenance metadata for experiment reproducibility."""
import hashlib
import importlib.metadata as meta
import os
import platform
import subprocess
from datetime import datetime, timezone

from . import constants as _constants

TRACKED_PACKAGES = ("numpy", "numba", "cma", "scipy", "matplotlib")


def _git(args):
    try:
        out = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def collect_provenance():
    """Return git commit, dirty state, constants.py hash, Python and key package versions."""
    pkgs = {}
    for name in TRACKED_PACKAGES:
        try:
            pkgs[name] = meta.version(name)
        except meta.PackageNotFoundError:
            pkgs[name] = None
    status = _git(["status", "--porcelain"])
    return dict(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_git(["rev-parse", "--short=12", "HEAD"]) or "unknown",
        git_dirty=bool(status) if status is not None else None,
        constants_sha256=_sha256(os.path.abspath(_constants.__file__)),
        python=platform.python_version(),
        packages=pkgs,
    )
