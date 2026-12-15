"""Path utilities for the Pie CLI.

This module provides functions for working with Pie-specific paths and directories.
"""

import os
from pathlib import Path


def get_default_config_path() -> Path:
    """Get the path to the default Python client configuration file."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "pie" / "client.toml"


def expand_tilde(path: str) -> Path:
    """Expand ~ in a path string to the user's home directory."""
    return Path(path).expanduser()
