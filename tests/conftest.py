"""Shared fixture: load the local-llm script against a throwaway HOME.

The script computes HOME/STATE/CONFIG/... at import time, so a fresh
importlib load with HOME pointed at tmp_path isolates every test from the
real machine (no servers, no real config touched).
"""
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "local-llm"


@pytest.fixture()
def llm(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    # the script has no .py extension: name the loader explicitly
    spec = importlib.util.spec_from_file_location(
        "local_llm_under_test", str(SCRIPT),
        loader=SourceFileLoader("local_llm_under_test", str(SCRIPT)))
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolves cls.__module__ via sys.modules at class creation
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    # cut the tests off from the live machine
    monkeypatch.setattr(mod, "healthy", lambda engine, timeout=1.5: False)
    monkeypatch.setattr(mod, "served_models", lambda engine: [])
    monkeypatch.setattr(mod, "_lms_map", lambda: {})
    monkeypatch.setattr(mod, "mtplx_bin", lambda: None)
    return mod
