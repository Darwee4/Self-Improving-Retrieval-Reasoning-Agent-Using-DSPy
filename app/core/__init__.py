"""
Core configuration and utilities for the self-improving RAG system.
"""

from .config import settings
from .logging import setup_logging

__all__ = ["settings", "setup_logging"]
