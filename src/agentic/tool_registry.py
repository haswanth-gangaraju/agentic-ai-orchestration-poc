"""Tool Registry - extensible tool system for agent capabilities.

Demonstrates:
- Plugin-style tool registration
- Input schema validation
- Tool execution with error handling and result wrapping
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolParameter:
    """A parameter definition for a tool."""

    name: str
    param_type: str  # "string", "number", "boolean", "list"
    required: bool = True
    description: str = ""
    default: Any = None


@dataclass
class ToolResult:
    """Result of a tool execution."""

    tool_name: str
    success: bool
    output: Any
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    """A callable tool that agents can use."""

    name: str
    description: str
    parameters: List[ToolParameter] = field(default_factory=list)
    execute_fn: Optional[Callable] = None
    tags: List[str] = field(default_factory=list)

    def validate_inputs(self, inputs: Dict[str, Any]) -> List[str]:
        """Validate inputs against parameter definitions. Returns list of errors."""
        errors = []
        for param in self.parameters:
            if param.required and param.name not in inputs:
                errors.append(f"Missing required parameter: {param.name}")
            if param.name in inputs:
                value = inputs[param.name]
                if param.param_type == "string" and not isinstance(value, str):
                    errors.append(
                        f"Parameter '{param.name}' must be string, got {type(value).__name__}"
                    )
                elif param.param_type == "number" and not isinstance(value, (int, float)):
                    errors.append(
                        f"Parameter '{param.name}' must be number, got {type(value).__name__}"
                    )
                elif param.param_type == "boolean" and not isinstance(value, bool):
                    errors.append(
                        f"Parameter '{param.name}' must be boolean, got {type(value).__name__}"
                    )
                elif param.param_type == "list" and not isinstance(value, list):
                    errors.append(
                        f"Parameter '{param.name}' must be list, got {type(value).__name__}"
                    )
        return errors

    def execute(self, inputs: Dict[str, Any]) -> ToolResult:
        """Execute the tool with given inputs."""
        errors = self.validate_inputs(inputs)
        if errors:
            return ToolResult(
                tool_name=self.name,
                success=False,
                output=None,
                error="; ".join(errors),
            )

        start = time.perf_counter()
        try:
            if self.execute_fn:
                output = self.execute_fn(**inputs)
            else:
                output = f"[{self.name}] executed with inputs: {inputs}"
            elapsed = (time.perf_counter() - start) * 1000
            return ToolResult(
                tool_name=self.name,
                success=True,
                output=output,
                execution_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ToolResult(
                tool_name=self.name,
                success=False,
                output=None,
                error=str(e),
                execution_time_ms=elapsed,
            )


class ToolRegistry:
    """Central registry for tools that agents can invoke."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found")
        del self._tools[name]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found")
        return self._tools[name]

    @property
    def all_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def find_by_tag(self, tag: str) -> List[Tool]:
        return [t for t in self._tools.values() if tag in t.tags]

    def execute(self, tool_name: str, inputs: Dict[str, Any]) -> ToolResult:
        """Execute a tool by name."""
        tool = self.get(tool_name)
        return tool.execute(inputs)

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return tool descriptions for agent consumption."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": [
                    {"name": p.name, "type": p.param_type, "required": p.required}
                    for p in t.parameters
                ],
                "tags": t.tags,
            }
            for t in self._tools.values()
        ]


# --- Built-in tools ---

def _web_search(query: str) -> str:
    """Simulated web search tool."""
    mock_results = {
        "drug interaction": "Found 15 relevant articles on drug-drug interactions...",
        "warfarin": "Warfarin interacts with many drugs including aspirin, NSAIDs...",
        "metformin": "Metformin: generally safe, monitor with contrast dye procedures...",
    }
    for key, result in mock_results.items():
        if key.lower() in query.lower():
            return result
    return f"Search results for '{query}': 3 relevant documents found."


def _database_query(query: str, database: str = "medical") -> str:
    """Simulated database query tool."""
    return json.dumps({
        "database": database,
        "query": query,
        "results": [
            {"id": 1, "relevance": 0.95, "summary": f"Result for: {query}"},
            {"id": 2, "relevance": 0.82, "summary": f"Related finding for: {query}"},
        ],
        "total_results": 2,
    })


def _code_execute(code: str, language: str = "python") -> str:
    """Simulated safe code execution tool."""
    return f"Code executed successfully ({language}, {len(code)} chars). Output: [simulated]"


def _file_read(path: str) -> str:
    """Simulated file read tool."""
    return f"Contents of {path}: [simulated file content]"


def create_default_tools() -> List[Tool]:
    """Create a default set of tools."""
    return [
        Tool(
            name="web_search",
            description="Search the web for information",
            parameters=[ToolParameter("query", "string", True, "Search query")],
            execute_fn=_web_search,
            tags=["search", "research"],
        ),
        Tool(
            name="database_query",
            description="Query a structured database",
            parameters=[
                ToolParameter("query", "string", True, "SQL-like query"),
                ToolParameter("database", "string", False, "Database name", "medical"),
            ],
            execute_fn=_database_query,
            tags=["data", "query"],
        ),
        Tool(
            name="code_execute",
            description="Execute code in a sandboxed environment",
            parameters=[
                ToolParameter("code", "string", True, "Code to execute"),
                ToolParameter("language", "string", False, "Programming language", "python"),
            ],
            execute_fn=_code_execute,
            tags=["code", "execution"],
        ),
        Tool(
            name="file_read",
            description="Read contents of a file",
            parameters=[ToolParameter("path", "string", True, "File path")],
            execute_fn=_file_read,
            tags=["file", "io"],
        ),
    ]
