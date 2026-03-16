# Multi-Agent Orchestration Engine

A Python-based platform demonstrating production-grade patterns for building, coordinating, and evaluating autonomous AI agent systems. No LLM API keys required -- the architecture and patterns are the point, not the model calls.

## What This Demonstrates

This POC implements the core infrastructure that powers real agentic AI systems, the layer between the LLM and the user that makes agents reliable, safe, and observable.

### Architecture Components

| Component | File | What It Shows |
|-----------|------|---------------|
| **Task Decomposer** | `task_decomposer.py` | DAG-based task breakdown with topological sorting, cycle detection, and dependency-aware execution ordering |
| **Agent Registry** | `agent_registry.py` | Capability-declared agents with proficiency scoring, lifecycle management (idle/busy/offline), and concurrency control |
| **Orchestrator** | `orchestrator.py` | Capability-based routing, DAG-aware execution, guardrail integration, and full trajectory recording |
| **Tool Registry** | `tool_registry.py` | Plugin-style tool system with input schema validation, error handling, and result wrapping |
| **Context Manager** | `context_manager.py` | Shared memory with namespace-based read/write isolation, deep-copy snapshots, and audit history |
| **Guardrails** | `guardrails.py` | PII detection/redaction (SSN, email, phone, CC), content safety filtering, token budget enforcement, composable check pipelines |
| **Evaluation Harness** | `evaluation.py` | Multi-dimensional quality scoring (completeness, accuracy, efficiency, safety, tool validity), trajectory recording, and aggregate statistics |
| **Demo Scenario** | `demo_pharma.py` | End-to-end drug interaction risk analysis using the full agent pipeline |

### Skills Mapping (Agentic AI Engineer Role)

| Skill Area | Where It Appears |
|------------|-----------------|
| Multi-agent coordination | Orchestrator routes subtasks to specialist agents based on capability matching |
| Task planning & decomposition | DAG construction with dependency resolution and topological ordering |
| Tool use & function calling | Extensible tool registry with schema validation and error-wrapped execution |
| Memory & context management | Namespace-isolated shared memory with access control policies |
| Safety & guardrails | PII detection, content filtering, token budgets, input/output validation pipelines |
| Observability & evaluation | Trajectory recording, multi-dimensional scoring, cross-run statistics |
| Production patterns | Registry pattern, access control, deep-copy isolation, composable pipelines |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the demo
python demo.py --verbose

# Run tests (133 tests)
pytest -v
```

## Demo: Drug Interaction Analysis

The included demo simulates a realistic multi-step research task:

> "Analyze drug interaction risks for a patient taking Warfarin, Aspirin, Metformin, Lisinopril, and Omeprazole"

The orchestrator:
1. **Decomposes** the task into 4 subtasks (ingest, search, analyze, validate)
2. **Routes** each subtask to the best-matched specialist agent
3. **Enforces** PII guardrails on patient data
4. **Records** the full execution trajectory
5. **Scores** the result across 5 quality dimensions

## Project Structure

```
agentic-ai-orchestration-poc/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── demo.py                          # CLI entry point
├── src/
│   └── agentic/
│       ├── __init__.py
│       ├── task_decomposer.py       # DAG-based task breakdown
│       ├── agent_registry.py        # Capability-declared agents
│       ├── orchestrator.py          # Subtask routing engine
│       ├── tool_registry.py         # Extensible tool system
│       ├── context_manager.py       # Shared memory with isolation
│       ├── guardrails.py            # Safety checks & PII detection
│       ├── evaluation.py            # Trajectory scoring & metrics
│       └── demo_pharma.py           # Drug interaction demo
└── tests/
    ├── test_task_decomposer.py      # 18 tests
    ├── test_agent_registry.py       # 20 tests
    ├── test_orchestrator.py         # 8 tests
    ├── test_tool_registry.py        # 18 tests
    ├── test_context_manager.py      # 17 tests
    ├── test_guardrails.py           # 20 tests
    └── test_evaluation.py           # 18 tests
```

## Dependencies

- Python 3.9+
- numpy (numerical scoring)
- pytest (testing)

No LLM SDKs, no API keys, no heavy frameworks. Pure architecture.

## Key Design Decisions

- **Capability-based routing** over hardcoded agent assignment -- agents declare what they can do, the orchestrator matches
- **Namespace isolation** for context -- agents only see what their policy allows, preventing data leakage
- **Composable guardrail pipelines** -- checks are functions, not configurations, making them testable and extensible
- **Trajectory-first evaluation** -- every agent action is recorded, enabling post-hoc analysis and comparison
- **DAG-based task planning** -- supports parallel execution paths and detects invalid dependency cycles at plan time
