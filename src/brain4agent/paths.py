"""Where the memory database lives when the caller does not say.

The default used to be ``./brain.db`` -- relative to whatever directory the
process happened to start in. That reasoning ("a database that quietly writes to
the home directory is hard to find") is sound for a script a person runs by hand
from their project, and wrong for the use this project actually has.

Two facts make a relative default a bug rather than a preference:

* An MCP server is spawned by a client with no promise about its working
  directory. Each client picks something different, and nothing in the protocol
  passes one.
* A CodeWhale plugin hook runs in the *active workspace*, and a plugin hook may
  not set ``working_dir`` (crates/engine/src/hooks/config.rs rejects it). Every
  project directory therefore got its own database.

The failure mode is the worst kind: each database looks correctly installed and
simply has no memories in it, because the memories went somewhere else. The
hook is silent when nothing matches, so "wrong file" is indistinguishable from
"nothing relevant".

A memory store is one long-lived thing per person, not one per directory. Real
use confirms it: the author's store holds thousands of sessions from many
projects, which is what makes cross-project recall work at all.

This module is the single definition of that location. ``cli.py`` and
``mcp_server.py`` both import it rather than each carrying a copy -- two copies
of a default is how a CLI ends up writing to one file while the server reads
another, which is the class of mistake D-031 and D-034 already cost us once.

Platform convention, no dependencies:

* Windows -- ``%LOCALAPPDATA%\\brain4agent\\brain.db``. ``LOCALAPPDATA`` and not
  ``APPDATA``: the roaming profile is copied between machines, and a SQLite file
  with a live ``-wal`` sibling does not survive that copy reliably.
* macOS -- ``~/Library/Application Support/brain4agent/brain.db``.
* Everything else -- ``$XDG_DATA_HOME/brain4agent/brain.db``, falling back to
  ``~/.local/share/brain4agent/brain.db``.

``BRAIN4AGENT_DB`` still wins over all of it, and ``--db`` wins over that. The
order is unchanged; only the last resort moved.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = "brain4agent"
DB_NAME = "brain.db"


def _home() -> Path:
    """The user's home directory.

    A function rather than a call to ``Path.home()`` at each use, because tests
    need to point the macOS and Linux branches at a temporary directory on a
    Windows machine -- and ``Path.home()`` reads ``USERPROFILE`` there, ignoring
    ``HOME`` entirely. Injecting the answer keeps the platform branches testable
    on any host instead of only the one they run on.
    """
    return Path.home()


def data_dir() -> Path:
    """The per-user directory this application may write to.

    Returns a path without creating it: ``MemoryStore`` already makes parents on
    demand (``Path.mkdir(parents=True, exist_ok=True)``), so a first run needs no
    separate initialisation step.
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_DIR
        return _home() / "AppData" / "Local" / APP_DIR
    if sys.platform == "darwin":
        return _home() / "Library" / "Application Support" / APP_DIR
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / APP_DIR
    return _home() / ".local" / "share" / APP_DIR


def platform_db_path() -> Path:
    """The database this user gets when nothing else says otherwise."""
    return data_dir() / DB_NAME


def default_db() -> Path:
    """``BRAIN4AGENT_DB`` if set, else the platform location.

    Absolute by construction. A relative path here would be resolved against
    whatever directory the caller happens to be in, which is the bug this module
    exists to remove.
    """
    env = os.environ.get("BRAIN4AGENT_DB")
    return Path(env) if env else platform_db_path()
