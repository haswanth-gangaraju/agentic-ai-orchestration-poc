"""Tests for the Task Decomposition Engine."""

import pytest

from agentic.task_decomposer import (
    Subtask,
    SubtaskStatus,
    TaskDAG,
    TaskDecomposer,
    research_analysis_template,
)


class TestSubtask:
    def test_default_status_is_pending(self):
        st = Subtask(task_id="t1", description="Do something")
        assert st.status == SubtaskStatus.PENDING

    def test_is_ready_no_dependencies(self):
        st = Subtask(task_id="t1", description="Do something")
        assert st.is_ready(set()) is True

    def test_is_ready_dependencies_met(self):
        st = Subtask(task_id="t2", description="Analyze", dependencies=["t1"])
        assert st.is_ready({"t1"}) is True

    def test_is_ready_dependencies_not_met(self):
        st = Subtask(task_id="t2", description="Analyze", dependencies=["t1"])
        assert st.is_ready(set()) is False

    def test_required_capabilities(self):
        st = Subtask(task_id="t1", description="Search", required_capabilities=["web_search"])
        assert "web_search" in st.required_capabilities

    def test_metadata_default_empty(self):
        st = Subtask(task_id="t1", description="test")
        assert st.metadata == {}


class TestTaskDAG:
    def test_add_and_retrieve_subtask(self):
        dag = TaskDAG(root_task="Test")
        st = Subtask(task_id="t1", description="Step 1")
        dag.add_subtask(st)
        assert "t1" in dag.subtasks

    def test_get_ready_tasks_initial(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.add_subtask(Subtask(task_id="t2", description="Step 2", dependencies=["t1"]))
        ready = dag.get_ready_tasks()
        assert len(ready) == 1
        assert ready[0].task_id == "t1"

    def test_get_ready_tasks_after_completion(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.add_subtask(Subtask(task_id="t2", description="Step 2", dependencies=["t1"]))
        dag.mark_completed("t1", "done")
        ready = dag.get_ready_tasks()
        assert len(ready) == 1
        assert ready[0].task_id == "t2"

    def test_mark_completed(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.mark_completed("t1", "result")
        assert dag.subtasks["t1"].status == SubtaskStatus.COMPLETED
        assert dag.subtasks["t1"].result == "result"

    def test_mark_completed_unknown_task_raises(self):
        dag = TaskDAG(root_task="Test")
        with pytest.raises(KeyError):
            dag.mark_completed("nonexistent", "result")

    def test_mark_failed(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.mark_failed("t1", "error occurred")
        assert dag.subtasks["t1"].status == SubtaskStatus.FAILED

    def test_is_complete_true(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.mark_completed("t1", "done")
        assert dag.is_complete() is True

    def test_is_complete_false(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        assert dag.is_complete() is False

    def test_has_failures(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="t1", description="Step 1"))
        dag.mark_failed("t1", "error")
        assert dag.has_failures() is True

    def test_topological_sort_linear(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="a", description="A"))
        dag.add_subtask(Subtask(task_id="b", description="B", dependencies=["a"]))
        dag.add_subtask(Subtask(task_id="c", description="C", dependencies=["b"]))
        order = dag.topological_sort()
        assert order.index("a") < order.index("b") < order.index("c")

    def test_topological_sort_cycle_detection(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="a", description="A", dependencies=["b"]))
        dag.add_subtask(Subtask(task_id="b", description="B", dependencies=["a"]))
        with pytest.raises(ValueError, match="Cycle"):
            dag.topological_sort()

    def test_topological_sort_missing_dependency(self):
        dag = TaskDAG(root_task="Test")
        dag.add_subtask(Subtask(task_id="a", description="A", dependencies=["missing"]))
        with pytest.raises(KeyError):
            dag.topological_sort()


class TestTaskDecomposer:
    def test_register_and_decompose(self):
        decomposer = TaskDecomposer()
        decomposer.register_template("research", research_analysis_template)
        dag = decomposer.decompose("Test task", "research")
        assert len(dag.subtasks) == 4

    def test_decompose_unknown_type_raises(self):
        decomposer = TaskDecomposer()
        with pytest.raises(ValueError, match="No template"):
            decomposer.decompose("Test task", "unknown_type")

    def test_available_templates(self):
        decomposer = TaskDecomposer()
        decomposer.register_template("research", research_analysis_template)
        assert "research" in decomposer.available_templates

    def test_make_id_unique(self):
        ids = {TaskDecomposer.make_id() for _ in range(100)}
        assert len(ids) == 100

    def test_research_template_dependencies(self):
        dag = research_analysis_template("Test")
        order = dag.topological_sort()
        assert order == ["gather", "analyze", "validate", "report"]
