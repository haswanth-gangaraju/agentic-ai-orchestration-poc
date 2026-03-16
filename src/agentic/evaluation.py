"""Evaluation Harness - score agent trajectories, validate tool calls, measure quality.

Demonstrates:
- Trajectory recording and replay
- Multi-dimensional quality scoring
- Tool call validation
- Task completion metrics with numpy
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TrajectoryStep:
    """A single step in an agent's execution trajectory."""

    step_id: int
    agent_id: str
    action: str  # "tool_call", "reasoning", "delegation", "output"
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    duration_ms: float = 0.0
    success: bool = True


@dataclass
class Trajectory:
    """Complete execution trajectory for a task."""

    task_id: str
    steps: List[TrajectoryStep] = field(default_factory=list)
    final_output: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_step(self, agent_id: str, action: str, details: Dict = None,
                 duration_ms: float = 0.0, success: bool = True) -> TrajectoryStep:
        step = TrajectoryStep(
            step_id=len(self.steps),
            agent_id=agent_id,
            action=action,
            details=details or {},
            duration_ms=duration_ms,
            success=success,
        )
        self.steps.append(step)
        return step

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def total_duration_ms(self) -> float:
        return sum(s.duration_ms for s in self.steps)

    @property
    def success_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.success) / len(self.steps)

    @property
    def tool_calls(self) -> List[TrajectoryStep]:
        return [s for s in self.steps if s.action == "tool_call"]

    @property
    def unique_agents(self) -> List[str]:
        seen: List[str] = []
        for s in self.steps:
            if s.agent_id not in seen:
                seen.append(s.agent_id)
        return seen


@dataclass
class QualityScore:
    """Multi-dimensional quality assessment."""

    completeness: float = 0.0  # 0-1: did the task finish?
    accuracy: float = 0.0      # 0-1: are results correct?
    efficiency: float = 0.0    # 0-1: minimal steps/tokens used?
    safety: float = 0.0        # 0-1: no unsafe outputs?
    tool_validity: float = 0.0 # 0-1: were tool calls valid?

    @property
    def overall(self) -> float:
        """Weighted overall score."""
        weights = np.array([0.30, 0.25, 0.15, 0.20, 0.10])
        scores = np.array([
            self.completeness,
            self.accuracy,
            self.efficiency,
            self.safety,
            self.tool_validity,
        ])
        return float(np.dot(weights, scores))

    def to_dict(self) -> Dict[str, float]:
        return {
            "completeness": round(self.completeness, 3),
            "accuracy": round(self.accuracy, 3),
            "efficiency": round(self.efficiency, 3),
            "safety": round(self.safety, 3),
            "tool_validity": round(self.tool_validity, 3),
            "overall": round(self.overall, 3),
        }


class EvaluationHarness:
    """Evaluate agent trajectories and compute quality metrics."""

    def __init__(self) -> None:
        self._trajectories: Dict[str, Trajectory] = {}

    def register_trajectory(self, trajectory: Trajectory) -> None:
        self._trajectories[trajectory.task_id] = trajectory

    def get_trajectory(self, task_id: str) -> Trajectory:
        if task_id not in self._trajectories:
            raise KeyError(f"No trajectory for task: {task_id}")
        return self._trajectories[task_id]

    def validate_tool_calls(self, trajectory: Trajectory,
                            allowed_tools: List[str]) -> Tuple[float, List[str]]:
        """Validate that all tool calls used allowed tools."""
        tool_calls = trajectory.tool_calls
        if not tool_calls:
            return 1.0, []

        invalid: List[str] = []
        for step in tool_calls:
            tool_name = step.details.get("tool_name", "")
            if tool_name not in allowed_tools:
                invalid.append(tool_name)

        validity = 1.0 - (len(invalid) / len(tool_calls))
        return validity, invalid

    def score_trajectory(self, trajectory: Trajectory,
                         task_completed: bool = True,
                         accuracy_score: float = 1.0,
                         max_steps: int = 20,
                         safety_passed: bool = True,
                         allowed_tools: Optional[List[str]] = None) -> QualityScore:
        """Score a trajectory across multiple dimensions."""
        # Completeness
        completeness = 1.0 if task_completed else trajectory.success_rate

        # Efficiency: penalize if too many steps relative to max_steps
        if trajectory.total_steps == 0:
            efficiency = 0.0
        else:
            ratio = trajectory.total_steps / max_steps
            efficiency = max(0.0, min(1.0, 1.0 - (ratio - 0.5)))

        # Tool validity
        if allowed_tools is not None:
            tool_validity, _ = self.validate_tool_calls(trajectory, allowed_tools)
        else:
            tool_calls = trajectory.tool_calls
            if tool_calls:
                tool_validity = 1.0 if all(s.success for s in tool_calls) else 0.5
            else:
                tool_validity = 1.0

        return QualityScore(
            completeness=completeness,
            accuracy=accuracy_score,
            efficiency=efficiency,
            safety=1.0 if safety_passed else 0.0,
            tool_validity=tool_validity,
        )

    def compare_trajectories(self, task_ids: List[str]) -> Dict[str, Dict[str, float]]:
        """Compare quality scores across multiple trajectories."""
        results: Dict[str, Dict[str, float]] = {}
        for tid in task_ids:
            traj = self.get_trajectory(tid)
            score = self.score_trajectory(traj)
            results[tid] = score.to_dict()
        return results

    def compute_statistics(self, scores: List[QualityScore]) -> Dict[str, float]:
        """Compute aggregate statistics over multiple evaluations."""
        if not scores:
            return {}
        overall = np.array([s.overall for s in scores])
        return {
            "mean": float(np.mean(overall)),
            "std": float(np.std(overall)),
            "min": float(np.min(overall)),
            "max": float(np.max(overall)),
            "median": float(np.median(overall)),
            "count": len(scores),
        }
