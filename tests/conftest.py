"""Shared pytest fixtures and utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Add the 3D scripts directory to sys.path so modules can be imported."""
    root = Path(__file__).resolve().parents[1]
    scripts_dir = root / "3D"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
