"""Shared process models for the book *Design: Process Synthesis and Optimization*."""
from .cstr import CSTRModel, VirtualLab
from .kinetics import BatchKinetics
from . import flowsheet, metaheuristics

__all__ = ["CSTRModel", "VirtualLab", "BatchKinetics"]
