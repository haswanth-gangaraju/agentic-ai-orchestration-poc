"""Agent Registry - register specialist agents with capability declarations.

Demonstrates:
- Capability-based agent registration and discovery
- Agent lifecycle management (active, idle, busy)
- Capability matching with scoring
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set


class AgentStatus(Enum):
    IDLE = "idle"
    BUSY = "busy"
    OFFLINE = "offline"


@dataclass
class AgentCapability:
    """A declared capability of an agent."""

    name: str
    proficiency: float = 1.0  # 0.0 to 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.proficiency <= 1.0:
            raise ValueError(
                f"Proficiency must be between 0.0 and 1.0, got {self.proficiency}"
            )


@dataclass
class Agent:
    """A specialist agent with declared capabilities."""

    agent_id: str
    name: str
    capabilities: List[AgentCapability] = field(default_factory=list)
    status: AgentStatus = AgentStatus.IDLE
    execute_fn: Optional[Callable] = None
    max_concurrent: int = 1
    _current_tasks: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def capability_names(self) -> Set[str]:
        return {c.name for c in self.capabilities}

    def has_capability(self, capability: str) -> bool:
        return capability in self.capability_names

    def get_proficiency(self, capability: str) -> float:
        for c in self.capabilities:
            if c.name == capability:
                return c.proficiency
        return 0.0

    def is_available(self) -> bool:
        return self.status != AgentStatus.OFFLINE and self._current_tasks < self.max_concurrent

    def execute(self, task_description: str, context: Dict[str, Any] = None) -> str:
        """Execute a task. Uses execute_fn if provided, otherwise returns a stub."""
        if self.execute_fn:
            return self.execute_fn(task_description, context or {})
        return f"[{self.name}] Completed: {task_description}"


class AgentRegistry:
    """Central registry for managing specialist agents."""

    def __init__(self) -> None:
        self._agents: Dict[str, Agent] = {}

    def register(self, agent: Agent) -> None:
        """Register an agent."""
        if agent.agent_id in self._agents:
            raise ValueError(f"Agent '{agent.agent_id}' is already registered")
        self._agents[agent.agent_id] = agent

    def unregister(self, agent_id: str) -> None:
        if agent_id not in self._agents:
            raise KeyError(f"Agent '{agent_id}' not found")
        del self._agents[agent_id]

    def get(self, agent_id: str) -> Agent:
        if agent_id not in self._agents:
            raise KeyError(f"Agent '{agent_id}' not found")
        return self._agents[agent_id]

    @property
    def all_agents(self) -> List[Agent]:
        return list(self._agents.values())

    @property
    def available_agents(self) -> List[Agent]:
        return [a for a in self._agents.values() if a.is_available()]

    def find_by_capability(self, capability: str) -> List[Agent]:
        """Find all agents that have a given capability."""
        return [a for a in self._agents.values() if a.has_capability(capability)]

    def find_best_match(self, required_capabilities: List[str]) -> Optional[Agent]:
        """Find the best available agent for a set of required capabilities.

        Scoring: sum of proficiency scores for matching capabilities,
        weighted by the fraction of required capabilities covered.
        """
        best_agent: Optional[Agent] = None
        best_score = -1.0

        for agent in self.available_agents:
            matched = [c for c in required_capabilities if agent.has_capability(c)]
            if not matched:
                continue
            coverage = len(matched) / len(required_capabilities)
            proficiency_sum = sum(agent.get_proficiency(c) for c in matched)
            score = coverage * proficiency_sum
            if score > best_score:
                best_score = score
                best_agent = agent

        return best_agent

    def set_status(self, agent_id: str, status: AgentStatus) -> None:
        agent = self.get(agent_id)
        agent.status = status

    def acquire(self, agent_id: str) -> Agent:
        """Mark an agent as busy for a task."""
        agent = self.get(agent_id)
        if not agent.is_available():
            raise RuntimeError(f"Agent '{agent_id}' is not available")
        agent._current_tasks += 1
        if agent._current_tasks >= agent.max_concurrent:
            agent.status = AgentStatus.BUSY
        return agent

    def release(self, agent_id: str) -> None:
        """Release an agent after task completion."""
        agent = self.get(agent_id)
        agent._current_tasks = max(0, agent._current_tasks - 1)
        if agent.status == AgentStatus.BUSY and agent._current_tasks < agent.max_concurrent:
            agent.status = AgentStatus.IDLE


def create_default_agents() -> List[Agent]:
    """Create a default set of specialist agents."""
    return [
        Agent(
            agent_id="researcher",
            name="Research Specialist",
            capabilities=[
                AgentCapability("research", 0.95),
                AgentCapability("web_search", 0.9),
                AgentCapability("fact_check", 0.8),
            ],
        ),
        Agent(
            agent_id="analyst",
            name="Data Analyst",
            capabilities=[
                AgentCapability("analysis", 0.95),
                AgentCapability("reasoning", 0.9),
                AgentCapability("statistics", 0.85),
            ],
        ),
        Agent(
            agent_id="coder",
            name="Code Specialist",
            capabilities=[
                AgentCapability("coding", 0.95),
                AgentCapability("code_review", 0.85),
                AgentCapability("debugging", 0.9),
            ],
        ),
        Agent(
            agent_id="reviewer",
            name="Review Specialist",
            capabilities=[
                AgentCapability("review", 0.95),
                AgentCapability("fact_check", 0.9),
                AgentCapability("summarization", 0.85),
                AgentCapability("writing", 0.8),
            ],
        ),
    ]
