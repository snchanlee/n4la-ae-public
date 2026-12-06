#!/usr/bin/env python3
"""Interactive, six-model quality and 32B reasoning runner."""
import sys

sys.dont_write_bytecode = True
from n4la_ae.paper import main

if __name__ == "__main__":
    raise SystemExit(main())
