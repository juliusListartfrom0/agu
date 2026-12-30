"""Public checkouts do not contain the separately licensed research inputs."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--public-checkout",
        action="store_true",
        help="Report tests needing absent local asset bundles as skipped. Default runs remain strict.",
    )


def pytest_runtest_setup(item):
    if not item.config.getoption("--public-checkout"):
        return
    for marker in item.iter_markers("local_asset"):
        for bundle in marker.args:
            path = item.config.rootpath / Path(bundle)
            if not path.exists():
                pytest.skip(f"local asset bundle absent: {path.name}")
