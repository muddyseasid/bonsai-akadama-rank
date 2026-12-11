"""Module execution entry point for `python3 -m bonsai_akadama_rank`."""

from __future__ import annotations

import sys
from typing import Sequence

from .cli import main


def run_module_entry(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI main and normalize return code."""
    code = main(argv)
    return int(code)


def _bootstrap() -> None:
    """Execute module entry and terminate interpreter with exit status."""
    exit_code = run_module_entry(sys.argv[1:])
    raise SystemExit(exit_code)


if __name__ == "__main__":
    _bootstrap()
