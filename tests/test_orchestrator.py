"""Tests for the Orchestrator."""

import pytest

from agentic.agent_registry import Agent, AgentCapability, AgentRegistry
from agentic.context_manager import ContextManager
from agentic.evaluation import EvaluationHarness
from agentic.guardrails import create_default_pipeline
from agentic.orchestrator import Orchestrator
from agentic.task_decomposer import Subtask, TaskDAG
from agentic.tool_registry import ToolRegistry


def _make_orchestrator(with_guardrails=False):
    """Helper to build a fully wired orchestrator."""
    agent_reg = AgentRegistry()
    agent_reg.register(Agent(
        agent_id="researcher",
        name="Researcher",
        capabilities=[AgentCapability("research", 0.9), AgentCapability("web_search", 0.8)],
        execute_fn=lambda task, ctx: f"researched: {task}",
    ))
    agent_reg.register(Agent(
        agent_id="analyst",
        name="Analyst",
        capabilities=[AgentCapability("analysis", 0.9), AgentCapability("reasoning", 0.85)],
        execute_fn=lambda task, ctx: f"analyzed: {task}",
    ))
    agent_reg.register(Agent(
        agent_id="reviewer",
        name="Reviewer",
        capabilities=[AgentCapability("review", 0.9), AgentCapability("fact_check", 0.85),
                       AgentCapability("writing", 0.8), AgentCapability("summarization", 0.8)],
        execute_fn=lambda task, ctx: f"reviewed: {task}",
    ))

    tool_reg = ToolRegistry()
    ctx = ContextManager()
    guardrails = create_default_pipeline() if with_guardrails else None

    return Orchestrator(agent_reg, tool_reg, ctx, guardrails)


class TestOrchestrator:
    def test_route_subtask_finds_agent(self):
        orch = _make_orchestrator()
        agent = orch.route_subtask(["research", "web_search"])
        assert agent is not None
        assert agent.agent_id == "researcher"

    def test_route_subtask_no_match(self):
        orch = _make_orchestrator()
        agent = orch.route_subtask(["dancing"])
        assert agent is None

    def test_run_simple_dag(self):
        orch = _make_orchestrator()
        dag = TaskDAG(root_task="Test task")
        dag.add_subtask(Subtask(
            task_id="step1", description="Research topic",
            required_capabilities=["research"],
        ))
        dag.add_subtask(Subtask(
            task_id="step2", description="Analyze findings",
            required_capabilities=["analysis"],
            dependencies=["step1"],
        ))
        result = orch.run(dag)
        assert result.success is True
        assert "step1" in result.outputs
        assert "step2" in result.outputs

    def test_run_records_trajectory(self):
        orch = _make_orchestrator()
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(
            task_id="s1", description="Do research",
            required_capabilities=["research"],
        ))
        result = orch.run(dag)
        assert result.trajectory is not None
        assert result.trajectory.total_steps > 0

    def test_run_dag_with_no_capable_agent(self):
        orch = _make_orchestrator()
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(
            task_id="s1", description="Dance",
            required_capabilities=["dancing"],
        ))
        result = orch.run(dag)
        assert result.success is False
        assert len(result.errors) > 0

    def test_run_dag_with_cycle_fails(self):
        orch = _make_orchestrator()
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="a", description="A", dependencies=["b"],
                                required_capabilities=["research"]))
        dag.add_subtask(Subtask(task_id="b", description="B", dependencies=["a"],
                                required_capabilities=["research"]))
        result = orch.run(dag)
        assert result.success is False
        assert any("Cycle" in e for e in result.errors)

    def test_run_with_guardrails_clean_input(self):
        orch = _make_orchestrator(with_guardrails=True)
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(
            task_id="s1", description="Analyze patient data",
            required_capabilities=["research"],
        ))
        result = orch.run(dag)
        assert result.success is True

    def test_run_stores_trajectory_in_evaluation(self):
        orch = _make_orchestrator()
        dag = TaskDAG(root_task="Eval test")
        dag.add_subtask(Subtask(
            task_id="s1", description="Do work",
            required_capabilities=["research"],
        ))
        orch.run(dag)
        traj = orch.evaluation.get_trajectory("Eval test")
        assert traj is not None
