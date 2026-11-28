"""Shared process models for the book *Design: Process Synthesis and Optimization*."""
from .cstr import CSTRModel, VirtualLab
from .kinetics import BatchKinetics

__all__ = ["CSTRModel", "VirtualLab", "BatchKinetics"]
