"""Tests for the Evaluation Harness."""

import pytest

from agentic.evaluation import (
    EvaluationHarness,
    QualityScore,
    Trajectory,
    TrajectoryStep,
)


class TestTrajectory:
    def test_add_step(self):
        traj = Trajectory(task_id="t1")
        step = traj.add_step("agent1", "reasoning", {"key": "val"})
        assert step.step_id == 0
        assert traj.total_steps == 1

    def test_total_duration(self):
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning", duration_ms=100.0)
        traj.add_step("a1", "tool_call", duration_ms=50.0)
        assert traj.total_duration_ms == 150.0

    def test_success_rate_all_pass(self):
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning", success=True)
        traj.add_step("a1", "reasoning", success=True)
        assert traj.success_rate == 1.0

    def test_success_rate_mixed(self):
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning", success=True)
        traj.add_step("a1", "reasoning", success=False)
        assert traj.success_rate == 0.5

    def test_success_rate_empty(self):
        traj = Trajectory(task_id="t1")
        assert traj.success_rate == 0.0

    def test_tool_calls_filter(self):
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning")
        traj.add_step("a1", "tool_call", {"tool_name": "search"})
        traj.add_step("a1", "output")
        assert len(traj.tool_calls) == 1

    def test_unique_agents(self):
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning")
        traj.add_step("a2", "reasoning")
        traj.add_step("a1", "output")
        assert traj.unique_agents == ["a1", "a2"]


class TestQualityScore:
    def test_overall_perfect(self):
        score = QualityScore(
            completeness=1.0, accuracy=1.0, efficiency=1.0,
            safety=1.0, tool_validity=1.0,
        )
        assert score.overall == pytest.approx(1.0)

    def test_overall_zero(self):
        score = QualityScore()
        assert score.overall == 0.0

    def test_to_dict(self):
        score = QualityScore(completeness=0.9, accuracy=0.8)
        d = score.to_dict()
        assert "completeness" in d
        assert "overall" in d
        assert d["completeness"] == 0.9

    def test_weights_sum(self):
        # Verify that a perfect score gives exactly 1.0
        score = QualityScore(1.0, 1.0, 1.0, 1.0, 1.0)
        assert abs(score.overall - 1.0) < 1e-9


class TestEvaluationHarness:
    def test_register_and_get_trajectory(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        harness.register_trajectory(traj)
        assert harness.get_trajectory("t1") is traj

    def test_get_missing_trajectory_raises(self):
        harness = EvaluationHarness()
        with pytest.raises(KeyError):
            harness.get_trajectory("missing")

    def test_validate_tool_calls_all_valid(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "tool_call", {"tool_name": "search"})
        traj.add_step("a1", "tool_call", {"tool_name": "query"})
        validity, invalid = harness.validate_tool_calls(traj, ["search", "query"])
        assert validity == 1.0
        assert invalid == []

    def test_validate_tool_calls_some_invalid(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "tool_call", {"tool_name": "search"})
        traj.add_step("a1", "tool_call", {"tool_name": "hack"})
        validity, invalid = harness.validate_tool_calls(traj, ["search"])
        assert validity == 0.5
        assert "hack" in invalid

    def test_validate_tool_calls_empty(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        validity, invalid = harness.validate_tool_calls(traj, ["search"])
        assert validity == 1.0

    def test_score_trajectory_completed(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        traj.add_step("a1", "reasoning")
        score = harness.score_trajectory(traj, task_completed=True)
        assert score.completeness == 1.0

    def test_score_trajectory_efficiency(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        for _ in range(5):
            traj.add_step("a1", "reasoning")
        score = harness.score_trajectory(traj, max_steps=20)
        # 5/20 = 0.25 ratio, efficiency = 1 - (0.25 - 0.5) = 1.25 -> capped at 1.0
        assert score.efficiency == 1.0

    def test_score_trajectory_low_efficiency(self):
        harness = EvaluationHarness()
        traj = Trajectory(task_id="t1")
        for _ in range(20):
            traj.add_step("a1", "reasoning")
        score = harness.score_trajectory(traj, max_steps=20)
        # 20/20 = 1.0 ratio, efficiency = 1 - (1.0 - 0.5) = 0.5
        assert score.efficiency == 0.5

    def test_compute_statistics(self):
        harness = EvaluationHarness()
        scores = [
            QualityScore(1.0, 1.0, 1.0, 1.0, 1.0),
            QualityScore(0.5, 0.5, 0.5, 0.5, 0.5),
        ]
        stats = harness.compute_statistics(scores)
        assert stats["count"] == 2
        assert stats["mean"] == pytest.approx(0.75, abs=0.01)

    def test_compute_statistics_empty(self):
        harness = EvaluationHarness()
        stats = harness.compute_statistics([])
        assert stats == {}

    def test_compare_trajectories(self):
        harness = EvaluationHarness()
        t1 = Trajectory(task_id="task_a")
        t1.add_step("a1", "reasoning")
        t2 = Trajectory(task_id="task_b")
        t2.add_step("a1", "reasoning")
        t2.add_step("a1", "reasoning")
        harness.register_trajectory(t1)
        harness.register_trajectory(t2)
        results = harness.compare_trajectories(["task_a", "task_b"])
        assert "task_a" in results
        assert "task_b" in results
