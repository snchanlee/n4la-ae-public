#!/usr/bin/env python3
"""Portable CPU-only entry point for the archived N4LA analytical scenario."""
from simulator.reference_checks import verify as verify  # Retained for Python callers.
from simulator.workflow import main

if not __debug__:
    raise RuntimeError(
        "Validation requires assertions: run without -O or PYTHONOPTIMIZE."
    )

if __name__ == "__main__":
    main()
