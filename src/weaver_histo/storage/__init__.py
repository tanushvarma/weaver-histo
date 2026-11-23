"""Local persistence for analysis runs, trained models, and manual user label corrections."""

from .local_store import LocalStore, RestoredResult, default_store

__all__ = ["LocalStore", "RestoredResult", "default_store"]
