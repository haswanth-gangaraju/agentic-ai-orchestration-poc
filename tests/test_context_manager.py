"""Tests for the Context Manager."""

import pytest

from agentic.context_manager import AccessPolicy, ContextManager, ScopedContextView


class TestContextManager:
    def test_write_and_read(self):
        ctx = ContextManager()
        ctx.write("agent1", "key1", "value1")
        assert ctx.read("agent1", "key1") == "value1"

    def test_read_missing_key_raises(self):
        ctx = ContextManager()
        with pytest.raises(KeyError):
            ctx.read("agent1", "missing_key")

    def test_namespace_isolation(self):
        ctx = ContextManager()
        ctx.write("agent1", "key1", "value_a", namespace="ns_a")
        ctx.write("agent1", "key1", "value_b", namespace="ns_b")
        assert ctx.read("agent1", "key1", namespace="ns_a") == "value_a"
        assert ctx.read("agent1", "key1", namespace="ns_b") == "value_b"

    def test_read_all(self):
        ctx = ContextManager()
        ctx.write("agent1", "k1", "v1")
        ctx.write("agent1", "k2", "v2")
        data = ctx.read_all("agent1")
        assert data == {"k1": "v1", "k2": "v2"}

    def test_exists(self):
        ctx = ContextManager()
        ctx.write("agent1", "key1", "value1")
        assert ctx.exists("key1") is True
        assert ctx.exists("missing") is False

    def test_delete(self):
        ctx = ContextManager()
        ctx.write("agent1", "key1", "value1")
        ctx.delete("agent1", "key1")
        assert ctx.exists("key1") is False

    def test_delete_missing_raises(self):
        ctx = ContextManager()
        with pytest.raises(KeyError):
            ctx.delete("agent1", "missing")

    def test_snapshot_is_deep_copy(self):
        ctx = ContextManager()
        ctx.write("agent1", "data", [1, 2, 3])
        snap = ctx.snapshot()
        snap["global"]["data"].append(4)
        assert ctx.read("agent1", "data") == [1, 2, 3]

    def test_history_tracking(self):
        ctx = ContextManager()
        ctx.write("agent1", "k1", "v1")
        ctx.write("agent2", "k2", "v2")
        history = ctx.get_history()
        assert len(history) == 2

    def test_history_filter_by_agent(self):
        ctx = ContextManager()
        ctx.write("agent1", "k1", "v1")
        ctx.write("agent2", "k2", "v2")
        history = ctx.get_history(agent_id="agent1")
        assert len(history) == 1
        assert history[0]["written_by"] == "agent1"

    def test_namespaces_list(self):
        ctx = ContextManager()
        ctx.write("a", "k", "v", namespace="ns1")
        assert "global" in ctx.namespaces
        assert "ns1" in ctx.namespaces


class TestAccessPolicy:
    def test_read_allowed(self):
        ctx = ContextManager()
        ctx.register_agent("agent1", AccessPolicy(
            agent_id="agent1",
            read_namespaces={"global", "data"},
            write_namespaces={"global"},
        ))
        ctx.write("agent1", "key", "value")
        assert ctx.read("agent1", "key") == "value"

    def test_read_denied(self):
        ctx = ContextManager()
        ctx.register_agent("agent1", AccessPolicy(
            agent_id="agent1",
            read_namespaces={"data"},
            write_namespaces={"data"},
        ))
        ctx.write("agent1", "key", "value", namespace="data")
        with pytest.raises(PermissionError):
            ctx.read("agent1", "key", namespace="global")

    def test_write_denied(self):
        ctx = ContextManager()
        ctx.register_agent("agent1", AccessPolicy(
            agent_id="agent1",
            read_namespaces={"global"},
            write_namespaces=set(),
        ))
        with pytest.raises(PermissionError):
            ctx.write("agent1", "key", "value")

    def test_cross_agent_isolation(self):
        ctx = ContextManager()
        ctx.register_agent("writer", AccessPolicy(
            agent_id="writer",
            read_namespaces={"global"},
            write_namespaces={"global", "private"},
        ))
        ctx.register_agent("reader", AccessPolicy(
            agent_id="reader",
            read_namespaces={"global"},
            write_namespaces=set(),
        ))
        ctx.write("writer", "secret", "data", namespace="private")
        with pytest.raises(PermissionError):
            ctx.read("reader", "secret", namespace="private")


class TestScopedContextView:
    def test_scoped_read_write(self):
        ctx = ContextManager()
        ctx.register_agent("agent1", AccessPolicy(
            agent_id="agent1",
            read_namespaces={"global"},
            write_namespaces={"global"},
        ))
        view = ctx.create_scoped_view("agent1")
        view.write("mykey", "myvalue")
        assert view.read("mykey") == "myvalue"

    def test_scoped_read_all(self):
        ctx = ContextManager()
        view = ctx.create_scoped_view("agent1")
        view.write("k1", "v1")
        view.write("k2", "v2")
        data = view.read_all()
        assert data == {"k1": "v1", "k2": "v2"}
