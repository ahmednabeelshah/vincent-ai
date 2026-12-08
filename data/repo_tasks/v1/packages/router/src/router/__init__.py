"""Tiny HTTP-free request router."""
from .app import Router
from .errors import NotFound

__all__ = ["Router", "NotFound"]
