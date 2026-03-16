"""Task Decomposition Engine - breaks complex tasks into subtask DAGs.

Demonstrates:
- Directed Acyclic Graph (DAG) construction for task dependencies
- Topological sorting for execution ordering
- Cycle detection to prevent invalid dependency chains
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class SubtaskStatus(Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Subtask:
    """A single unit of work within a decomposed task."""

    task_id: str
    description: str
    required_capabilities: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    status: SubtaskStatus = SubtaskStatus.PENDING
    result: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    def is_ready(self, completed_ids: Set[str]) -> bool:
        """Check if all dependencies are satisfied."""
        return all(dep in completed_ids for dep in self.dependencies)


@dataclass
class TaskDAG:
    """Directed Acyclic Graph of subtasks."""

    root_task: str
    subtasks: Dict[str, Subtask] = field(default_factory=dict)

    def add_subtask(self, subtask: Subtask) -> None:
        """Add a subtask to the DAG."""
        self.subtasks[subtask.task_id] = subtask

    def get_ready_tasks(self) -> List[Subtask]:
        """Return subtasks whose dependencies are all completed."""
        completed = {
            tid
            for tid, st in self.subtasks.items()
            if st.status == SubtaskStatus.COMPLETED
        }
        return [
            st
            for st in self.subtasks.values()
            if st.status == SubtaskStatus.PENDING and st.is_ready(completed)
        ]

    def mark_completed(self, task_id: str, result: str) -> None:
        if task_id not in self.subtasks:
            raise KeyError(f"Unknown subtask: {task_id}")
        self.subtasks[task_id].status = SubtaskStatus.COMPLETED
        self.subtasks[task_id].result = result

    def mark_failed(self, task_id: str, error: str) -> None:
        if task_id not in self.subtasks:
            raise KeyError(f"Unknown subtask: {task_id}")
        self.subtasks[task_id].status = SubtaskStatus.FAILED
        self.subtasks[task_id].result = error

    def is_complete(self) -> bool:
        return all(
            st.status == SubtaskStatus.COMPLETED for st in self.subtasks.values()
        )

    def has_failures(self) -> bool:
        return any(
            st.status == SubtaskStatus.FAILED for st in self.subtasks.values()
        )

    def topological_sort(self) -> List[str]:
        """Return task IDs in valid execution order. Raises ValueError on cycles."""
        visited: Set[str] = set()
        temp_mark: Set[str] = set()
        order: List[str] = []

        def visit(node_id: str) -> None:
            if node_id in temp_mark:
                raise ValueError(f"Cycle detected involving task: {node_id}")
            if node_id in visited:
                return
            temp_mark.add(node_id)
            subtask = self.subtasks[node_id]
            for dep_id in subtask.dependencies:
                if dep_id not in self.subtasks:
                    raise KeyError(f"Dependency {dep_id} not found in DAG")
                visit(dep_id)
            temp_mark.remove(node_id)
            visited.add(node_id)
            order.append(node_id)

        for tid in self.subtasks:
            if tid not in visited:
                visit(tid)
        return order


class TaskDecomposer:
    """Decomposes high-level tasks into subtask DAGs using rule-based templates."""

    def __init__(self) -> None:
        self._templates: Dict[str, callable] = {}

    def register_template(self, task_type: str, decompose_fn) -> None:
        """Register a decomposition template for a task type."""
        self._templates[task_type] = decompose_fn

    @property
    def available_templates(self) -> List[str]:
        return list(self._templates.keys())

    def decompose(self, task_description: str, task_type: str) -> TaskDAG:
        """Decompose a task using the registered template for its type."""
        if task_type not in self._templates:
            raise ValueError(
                f"No template for task type '{task_type}'. "
                f"Available: {self.available_templates}"
            )
        return self._templates[task_type](task_description)

    @staticmethod
    def make_id() -> str:
        return uuid.uuid4().hex[:8]


def research_analysis_template(task_description: str) -> TaskDAG:
    """Built-in template: research-then-analyze-then-report pattern."""
    dag = TaskDAG(root_task=task_description)

    gather = Subtask(
        task_id="gather",
        description=f"Gather relevant data for: {task_description}",
        required_capabilities=["research", "web_search"],
    )
    analyze = Subtask(
        task_id="analyze",
        description=f"Analyze gathered data for: {task_description}",
        required_capabilities=["analysis", "reasoning"],
        dependencies=["gather"],
    )
    validate = Subtask(
        task_id="validate",
        description=f"Validate analysis results for: {task_description}",
        required_capabilities=["review", "fact_check"],
        dependencies=["analyze"],
    )
    report = Subtask(
        task_id="report",
        description=f"Generate final report for: {task_description}",
        required_capabilities=["writing", "summarization"],
        dependencies=["validate"],
    )

    for st in [gather, analyze, validate, report]:
        dag.add_subtask(st)

    return dag
