"""Shared inputs for the Codex development folder."""

from pathlib import Path


SHARED = Path(__file__).resolve().parents[2] / "shared"
DATA = SHARED / "data"
CACHE = SHARED / ".data-cache"
