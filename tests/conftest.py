"""Pytest configuration: keep the default `pytest` run fast by deselecting
`@pytest.mark.slow` tests unless `--slow`, `-m`, `-k`, or explicit test paths are given.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="run slow physics gates and exhaustive sweeps",
    )


def _should_skip_slow(config):
    if config.getoption("--slow"):
        return False
    # Respect explicit user intent: -m ..., -k ..., or explicit file/node paths.
    if config.option.markexpr or config.option.keyword:
        return False
    if getattr(config, "args_source", None) == pytest.Config.ArgsSource.ARGS:
        return False
    return True


def pytest_collection_modifyitems(config, items):
    if not _should_skip_slow(config):
        return

    kept, deselected = [], []
    for item in items:
        if item.get_closest_marker("slow") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
        config._slow_deselected = len(deselected)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _should_skip_slow(config) or hasattr(config, "workerinput"):
        return
    n = getattr(config, "_slow_deselected", 0)
    prefix = f"{n} slow tests" if n else "slow tests"
    terminalreporter.write_line(
        f"Note: {prefix} deselected by default; run `uv run pytest --slow` for the full suite."
    )
