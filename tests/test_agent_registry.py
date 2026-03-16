"""Tests for the Agent Registry."""

import pytest

from agentic.agent_registry import (
    Agent,
    AgentCapability,
    AgentRegistry,
    AgentStatus,
    create_default_agents,
)


class TestAgentCapability:
    def test_valid_proficiency(self):
        cap = AgentCapability("research", 0.8)
        assert cap.proficiency == 0.8

    def test_invalid_proficiency_raises(self):
        with pytest.raises(ValueError):
            AgentCapability("research", 1.5)

    def test_negative_proficiency_raises(self):
        with pytest.raises(ValueError):
            AgentCapability("research", -0.1)


class TestAgent:
    def test_capability_names(self):
        agent = Agent(
            agent_id="a1", name="Test",
            capabilities=[AgentCapability("research", 0.9), AgentCapability("coding", 0.8)],
        )
        assert agent.capability_names == {"research", "coding"}

    def test_has_capability(self):
        agent = Agent(
            agent_id="a1", name="Test",
            capabilities=[AgentCapability("research", 0.9)],
        )
        assert agent.has_capability("research") is True
        assert agent.has_capability("coding") is False

    def test_get_proficiency(self):
        agent = Agent(
            agent_id="a1", name="Test",
            capabilities=[AgentCapability("research", 0.9)],
        )
        assert agent.get_proficiency("research") == 0.9
        assert agent.get_proficiency("missing") == 0.0

    def test_is_available_default(self):
        agent = Agent(agent_id="a1", name="Test")
        assert agent.is_available() is True

    def test_is_available_offline(self):
        agent = Agent(agent_id="a1", name="Test", status=AgentStatus.OFFLINE)
        assert agent.is_available() is False

    def test_execute_default(self):
        agent = Agent(agent_id="a1", name="Test Agent")
        result = agent.execute("do something")
        assert "Test Agent" in result
        assert "do something" in result

    def test_execute_custom_fn(self):
        agent = Agent(
            agent_id="a1", name="Test",
            execute_fn=lambda task, ctx: f"custom: {task}",
        )
        result = agent.execute("hello")
        assert result == "custom: hello"


class TestAgentRegistry:
    def test_register_and_get(self):
        reg = AgentRegistry()
        agent = Agent(agent_id="a1", name="Test")
        reg.register(agent)
        assert reg.get("a1") is agent

    def test_register_duplicate_raises(self):
        reg = AgentRegistry()
        reg.register(Agent(agent_id="a1", name="Test"))
        with pytest.raises(ValueError):
            reg.register(Agent(agent_id="a1", name="Test2"))

    def test_unregister(self):
        reg = AgentRegistry()
        reg.register(Agent(agent_id="a1", name="Test"))
        reg.unregister("a1")
        with pytest.raises(KeyError):
            reg.get("a1")

    def test_unregister_missing_raises(self):
        reg = AgentRegistry()
        with pytest.raises(KeyError):
            reg.unregister("nonexistent")

    def test_find_by_capability(self):
        reg = AgentRegistry()
        reg.register(Agent(
            agent_id="a1", name="Researcher",
            capabilities=[AgentCapability("research", 0.9)],
        ))
        reg.register(Agent(
            agent_id="a2", name="Coder",
            capabilities=[AgentCapability("coding", 0.9)],
        ))
        found = reg.find_by_capability("research")
        assert len(found) == 1
        assert found[0].agent_id == "a1"

    def test_find_best_match(self):
        reg = AgentRegistry()
        reg.register(Agent(
            agent_id="a1", name="Researcher",
            capabilities=[AgentCapability("research", 0.9), AgentCapability("web_search", 0.7)],
        ))
        reg.register(Agent(
            agent_id="a2", name="Coder",
            capabilities=[AgentCapability("coding", 0.95)],
        ))
        best = reg.find_best_match(["research", "web_search"])
        assert best is not None
        assert best.agent_id == "a1"

    def test_find_best_match_no_match(self):
        reg = AgentRegistry()
        reg.register(Agent(agent_id="a1", name="Test", capabilities=[AgentCapability("coding", 0.9)]))
        result = reg.find_best_match(["dancing"])
        assert result is None

    def test_acquire_and_release(self):
        reg = AgentRegistry()
        reg.register(Agent(agent_id="a1", name="Test", max_concurrent=1))
        agent = reg.acquire("a1")
        assert agent.status == AgentStatus.BUSY
        reg.release("a1")
        assert agent.status == AgentStatus.IDLE

    def test_acquire_unavailable_raises(self):
        reg = AgentRegistry()
        reg.register(Agent(agent_id="a1", name="Test", max_concurrent=1))
        reg.acquire("a1")
        with pytest.raises(RuntimeError):
            reg.acquire("a1")

    def test_default_agents(self):
        agents = create_default_agents()
        assert len(agents) == 4
        ids = {a.agent_id for a in agents}
        assert "researcher" in ids
        assert "analyst" in ids
        assert "coder" in ids
        assert "reviewer" in ids
