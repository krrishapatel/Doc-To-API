"""Test isolation for the two on-disk stores.

Both stores are plain directories resolved from a module-level global, and the
defaults are relative paths, so without this every test run wrote real files into
whatever directory pytest happened to start in. That was survivable while nothing
was capped. It stopped being survivable once the free tier limited how many
templates may exist, because leftovers from a previous run then push a later run
over the limit and tests fail for a reason that has nothing to do with the code.
"""

import pytest

from app import billing, templates


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(templates, "TEMPLATES_DIR", tmp_path / "templates")
    monkeypatch.setattr(billing, "USAGE_DIR", tmp_path / "usage")
    yield
