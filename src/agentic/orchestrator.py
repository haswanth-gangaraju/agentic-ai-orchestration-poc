"""Orchestrator - route subtasks to the right specialist agent.

Demonstrates:
- Capability-based routing
- DAG-aware execution with dependency resolution
- Full trajectory recording
- Integration of all subsystems (agents, tools, context, guardrails, evaluation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agentic.agent_registry import Agent, AgentRegistry
from agentic.context_manager import ContextManager
from agentic.evaluation import EvaluationHarness, Trajectory
from agentic.guardrails import GuardrailPipeline
from agentic.task_decomposer import SubtaskStatus, TaskDAG
from agentic.tool_registry import ToolRegistry


@dataclass
class OrchestrationResult:
    """Result of orchestrating a full task."""

    task_description: str
    success: bool
    outputs: Dict[str, str] = field(default_factory=dict)
    trajectory: Optional[Trajectory] = None
    errors: List[str] = field(default_factory=list)


class Orchestrator:
    """Routes subtasks to specialist agents based on capability matching."""

    def __init__(
        self,
        agent_registry: AgentRegistry,
        tool_registry: ToolRegistry,
        context_manager: ContextManager,
        guardrails: Optional[GuardrailPipeline] = None,
        evaluation: Optional[EvaluationHarness] = None,
    ) -> None:
        self.agents = agent_registry
        self.tools = tool_registry
        self.context = context_manager
        self.guardrails = guardrails
        self.evaluation = evaluation or EvaluationHarness()

    def route_subtask(self, required_capabilities: List[str]) -> Optional[Agent]:
        """Find the best agent for a set of required capabilities."""
        return self.agents.find_best_match(required_capabilities)

    def execute_subtask(
        self,
        agent: Agent,
        task_description: str,
        trajectory: Trajectory,
    ) -> str:
        """Execute a subtask with an agent, recording the trajectory."""
        # Input guardrail check
        if self.guardrails:
            input_report = self.guardrails.validate_input(task_description)
            if not input_report.passed:
                blocked = input_report.blocked_checks
                error_msg = "; ".join(c.message for c in blocked)
                trajectory.add_step(
                    agent_id=agent.agent_id,
                    action="guardrail_block",
                    details={"reason": error_msg},
                    success=False,
                )
                raise ValueError(f"Input blocked by guardrails: {error_msg}")

        # Token budget check (estimate ~100 tokens per subtask)
        if self.guardrails and self.guardrails.token_budget:
            budget_check = self.guardrails.check_token_budget(100, label=task_description[:50])
            if budget_check.result.value == "block":
                trajectory.add_step(
                    agent_id=agent.agent_id,
                    action="budget_block",
                    details={"reason": budget_check.message},
                    success=False,
                )
                raise ValueError(f"Token budget exceeded: {budget_check.message}")

        # Build context for the agent
        try:
            ctx = self.context.read_all(agent.agent_id)
        except (PermissionError, KeyError):
            ctx = {}

        # Execute
        result = agent.execute(task_description, ctx)

        # Record trajectory
        trajectory.add_step(
            agent_id=agent.agent_id,
            action="reasoning",
            details={"task": task_description, "result_preview": result[:200] if result else ""},
            success=True,
        )

        # Output guardrail check
        if self.guardrails:
            output_report = self.guardrails.validate_output(result)
            if not output_report.passed:
                blocked = output_report.blocked_checks
                error_msg = "; ".join(c.message for c in blocked)
                trajectory.add_step(
                    agent_id=agent.agent_id,
                    action="output_guardrail_block",
                    details={"reason": error_msg},
                    success=False,
                )
                raise ValueError(f"Output blocked by guardrails: {error_msg}")

        # Store result in context
        try:
            self.context.write(agent.agent_id, f"result_{trajectory.task_id}", result)
        except PermissionError:
            pass  # Agent may not have write access

        return result

    def run(self, dag: TaskDAG) -> OrchestrationResult:
        """Execute a full task DAG, respecting dependencies."""
        trajectory = Trajectory(task_id=dag.root_task)
        outputs: Dict[str, str] = {}
        errors: List[str] = []

        # Validate DAG (check for cycles)
        try:
            execution_order = dag.topological_sort()
        except ValueError as e:
            return OrchestrationResult(
                task_description=dag.root_task,
                success=False,
                errors=[str(e)],
                trajectory=trajectory,
            )

        # Execute in topological order
        for task_id in execution_order:
            subtask = dag.subtasks[task_id]

            # Find the right agent
            agent = self.route_subtask(subtask.required_capabilities)
            if agent is None:
                error = f"No agent found for capabilities: {subtask.required_capabilities}"
                errors.append(error)
                dag.mark_failed(task_id, error)
                trajectory.add_step(
                    agent_id="orchestrator",
                    action="routing_failure",
                    details={"task_id": task_id, "required": subtask.required_capabilities},
                    success=False,
                )
                continue

            # Acquire the agent
            try:
                self.agents.acquire(agent.agent_id)
            except RuntimeError:
                error = f"Agent '{agent.agent_id}' is not available"
                errors.append(error)
                dag.mark_failed(task_id, error)
                continue

            # Execute the subtask
            try:
                result = self.execute_subtask(agent, subtask.description, trajectory)
                outputs[task_id] = result
                dag.mark_completed(task_id, result)
            except Exception as e:
                errors.append(f"Task '{task_id}' failed: {e}")
                dag.mark_failed(task_id, str(e))
            finally:
                self.agents.release(agent.agent_id)

        # Determine overall success
        success = dag.is_complete()
        trajectory.final_output = outputs.get(execution_order[-1]) if execution_order else None

        # Register trajectory for evaluation
        self.evaluation.register_trajectory(trajectory)

        return OrchestrationResult(
            task_description=dag.root_task,
            success=success,
            outputs=outputs,
            trajectory=trajectory,
            errors=errors,
        )
