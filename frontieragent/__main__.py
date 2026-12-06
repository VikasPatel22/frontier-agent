"""Module entrypoint for `python -m frontieragent`."""

from __future__ import annotations

import sys

try:
    from .cli import main
except ImportError:
    from frontieragent.cli import main

if __name__ == "__main__":
    sys.exit(main())
