"""Ensure compatibility checks never retry a partially completed sync."""

import pytest

from sce_poc.compile_catalog import CatalogSession


def session_with(engine):
    session = object.__new__(CatalogSession)
    session.engine = engine
    return session


def test_internal_type_error_is_not_retried():
    class Engine:
        calls = 0

        def sync(self, *, publish, enrich, relations, recompile, fail_fast):
            self.calls += 1
            raise TypeError("internal failure")

    engine = Engine()
    with pytest.raises(TypeError, match="internal failure"):
        session_with(engine).sync()
    assert engine.calls == 1


def test_legacy_engine_called_once_and_fail_fast_fails_closed():
    class Engine:
        calls = 0

        def sync(self, *, publish, enrich, relations, recompile):
            self.calls += 1
            return {"ok": True}

    engine = Engine()
    assert session_with(engine).sync() == {"ok": True}
    assert engine.calls == 1
    with pytest.raises(TypeError, match="does not support fail_fast"):
        session_with(engine).sync(fail_fast=True)
    assert engine.calls == 1
