"""Small helpers shared by recipe entry-point scripts."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable

from cli_args import add_decisions, default_out_dir


def setup_matplotlib() -> None:
    """Force the non-interactive backend before pyplot is imported."""
    import matplotlib

    matplotlib.use("Agg")


def parse_recipe_args(
    description: str,
    decisions: Iterable[str],
    configure: Callable[[argparse.ArgumentParser], None] | None = None,
):
    """Build the standard recipe parser and resolve ``args.out_dir``."""
    parser = argparse.ArgumentParser(description=description)
    add_decisions(parser, *decisions)
    parser.add_argument("--out-dir", default=None)
    if configure is not None:
        configure(parser)
    args = parser.parse_args()
    args.out_dir = args.out_dir or default_out_dir(args)
    return args
