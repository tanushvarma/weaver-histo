"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_local_store(tmp_path, monkeypatch):
    """Keep every test (including Streamlit AppTest runs) out of the user's real `.weaver_histo_data/`."""
    monkeypatch.setenv("WEAVER_HISTO_DATA", str(tmp_path / "weaver_histo_data"))
