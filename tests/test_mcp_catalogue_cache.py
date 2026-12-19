"""Cached tool catalogues remain readable while a server is discovering tools."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event

import pytest
from jarvis.tools import registry


pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture
def discovery(monkeypatch):
    monkeypatch.setattr(registry, "_mcp_config_cache", {})
    monkeypatch.setattr(registry, "_mcp_tools_cache", {})
    entered = Event()
    release = Event()
    stalled = Event()

    def discover(config):
        if not config:
            return {}, {}
        if stalled.is_set():
            entered.set()
            assert release.wait(10), "Fixture discovery did not receive its release signal"
        server = next(iter(config))
        capability = "latest" if stalled.is_set() else "previous"
        name = f"{server}__{capability}"
        return {name: registry.ToolSpec(name, capability)}, {}

    monkeypatch.setattr(registry, "discover_mcp_tools", discover)
    return entered, release, stalled


def test_refresh_leaves_the_last_complete_catalogue_readable(discovery):
    entered, release, stalled = discovery
    prior, _ = registry.initialize_mcp_tools({"fixture": {"command": "fixture"}}, verbose=False)
    stalled.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        refresh = pool.submit(registry.refresh_mcp_tools, verbose=False)
        try:
            assert entered.wait(2)
            cached = pool.submit(registry.get_cached_mcp_tools).result(timeout=1)
            assert cached == prior
            assert not refresh.done()
        finally:
            release.set()
        updated, errors = refresh.result(timeout=2)

    assert errors == {}
    assert list(updated) == ["fixture__latest"]
    assert registry.get_cached_mcp_tools() == updated


def test_reinitialization_hides_retired_tools_while_discovery_is_pending(discovery):
    entered, release, stalled = discovery
    registry.initialize_mcp_tools({"retired": {"command": "retired"}}, verbose=False)
    stalled.set()

    def read_catalogue():
        return registry.get_cached_mcp_tools(), registry.is_mcp_cache_initialized()

    with ThreadPoolExecutor(max_workers=2) as pool:
        initialize = pool.submit(
            registry.initialize_mcp_tools, {"replacement": {"command": "replacement"}}, verbose=False,
        )
        try:
            assert entered.wait(2)
            assert pool.submit(read_catalogue).result(timeout=1) == ({}, False)
        finally:
            release.set()
        updated, errors = initialize.result(timeout=2)

    assert errors == {}
    assert list(updated) == ["replacement__latest"]
    assert read_catalogue() == (updated, True)



def test_empty_reinitialisation_retires_a_catalogue_after_in_flight_refresh(discovery):
    entered, release, stalled = discovery
    registry.initialize_mcp_tools({"retired": {"command": "retired"}}, verbose=False)
    stalled.set()
    clearing_started = Event()

    def clear_catalogue():
        clearing_started.set()
        return registry.initialize_mcp_tools({}, verbose=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        refresh = pool.submit(registry.refresh_mcp_tools, verbose=False)
        try:
            assert entered.wait(2)
            clear = pool.submit(clear_catalogue)
            assert clearing_started.wait(2)
            with pytest.raises(TimeoutError):
                clear.result(timeout=1)
        finally:
            release.set()

        updated, errors = refresh.result(timeout=2)
        assert errors == {}
        assert list(updated) == ["retired__latest"]
        assert clear.result(timeout=2) == ({}, {})

    assert registry.get_cached_mcp_tools() == {}
    assert not registry.is_mcp_cache_initialized()
    assert registry.refresh_mcp_tools(verbose=False) == ({}, {})
