"""Tests for the Tool Registry."""

import pytest

from agentic.tool_registry import (
    Tool,
    ToolParameter,
    ToolRegistry,
    ToolResult,
    create_default_tools,
)


class TestToolParameter:
    def test_basic_creation(self):
        p = ToolParameter("query", "string", True, "Search query")
        assert p.name == "query"
        assert p.param_type == "string"
        assert p.required is True


class TestTool:
    def test_validate_inputs_pass(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("query", "string")],
        )
        errors = tool.validate_inputs({"query": "hello"})
        assert errors == []

    def test_validate_inputs_missing_required(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("query", "string", required=True)],
        )
        errors = tool.validate_inputs({})
        assert len(errors) == 1
        assert "Missing" in errors[0]

    def test_validate_inputs_wrong_type_string(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("query", "string")],
        )
        errors = tool.validate_inputs({"query": 42})
        assert len(errors) == 1
        assert "must be string" in errors[0]

    def test_validate_inputs_wrong_type_number(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("count", "number")],
        )
        errors = tool.validate_inputs({"count": "five"})
        assert len(errors) == 1
        assert "must be number" in errors[0]

    def test_validate_inputs_wrong_type_boolean(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("flag", "boolean")],
        )
        errors = tool.validate_inputs({"flag": "true"})
        assert len(errors) == 1
        assert "must be boolean" in errors[0]

    def test_validate_inputs_wrong_type_list(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("items", "list")],
        )
        errors = tool.validate_inputs({"items": "not a list"})
        assert len(errors) == 1
        assert "must be list" in errors[0]

    def test_execute_default(self):
        tool = Tool(name="test", description="Test tool", parameters=[])
        result = tool.execute({})
        assert result.success is True
        assert "test" in result.output

    def test_execute_custom_fn(self):
        tool = Tool(
            name="adder",
            description="Add numbers",
            parameters=[
                ToolParameter("a", "number"),
                ToolParameter("b", "number"),
            ],
            execute_fn=lambda a, b: a + b,
        )
        result = tool.execute({"a": 3, "b": 4})
        assert result.success is True
        assert result.output == 7

    def test_execute_validation_failure(self):
        tool = Tool(
            name="test",
            description="Test tool",
            parameters=[ToolParameter("query", "string", required=True)],
        )
        result = tool.execute({})
        assert result.success is False
        assert "Missing" in result.error

    def test_execute_exception_handling(self):
        tool = Tool(
            name="broken",
            description="Broken tool",
            parameters=[],
            execute_fn=lambda: 1 / 0,
        )
        result = tool.execute({})
        assert result.success is False
        assert "division by zero" in result.error


class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        tool = Tool(name="test", description="Test")
        reg.register(tool)
        assert reg.get("test") is tool

    def test_register_duplicate_raises(self):
        reg = ToolRegistry()
        reg.register(Tool(name="test", description="Test"))
        with pytest.raises(ValueError):
            reg.register(Tool(name="test", description="Test2"))

    def test_unregister(self):
        reg = ToolRegistry()
        reg.register(Tool(name="test", description="Test"))
        reg.unregister("test")
        with pytest.raises(KeyError):
            reg.get("test")

    def test_find_by_tag(self):
        reg = ToolRegistry()
        reg.register(Tool(name="search", description="Search", tags=["research"]))
        reg.register(Tool(name="code", description="Code", tags=["coding"]))
        found = reg.find_by_tag("research")
        assert len(found) == 1
        assert found[0].name == "search"

    def test_execute_by_name(self):
        reg = ToolRegistry()
        reg.register(Tool(
            name="echo",
            description="Echo",
            parameters=[ToolParameter("msg", "string")],
            execute_fn=lambda msg: f"echo: {msg}",
        ))
        result = reg.execute("echo", {"msg": "hello"})
        assert result.success is True
        assert result.output == "echo: hello"

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register(Tool(name="t1", description="Tool 1", tags=["a"]))
        reg.register(Tool(name="t2", description="Tool 2", tags=["b"]))
        listing = reg.list_tools()
        assert len(listing) == 2
        names = {t["name"] for t in listing}
        assert names == {"t1", "t2"}

    def test_default_tools_web_search(self):
        tools = create_default_tools()
        reg = ToolRegistry()
        for t in tools:
            reg.register(t)
        result = reg.execute("web_search", {"query": "warfarin interactions"})
        assert result.success is True
        assert "Warfarin" in result.output

    def test_default_tools_database_query(self):
        tools = create_default_tools()
        reg = ToolRegistry()
        for t in tools:
            reg.register(t)
        result = reg.execute("database_query", {"query": "SELECT * FROM drugs"})
        assert result.success is True
        assert "results" in result.output
