"""Context Manager - shared memory between agents with read/write isolation.

Demonstrates:
- Namespaced context storage
- Read/write access control per agent
- Context snapshots for auditing
- Scoped context views for isolation
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class ContextEntry:
    """A single entry in the shared context."""

    key: str
    value: Any
    written_by: str
    timestamp: float = field(default_factory=time.time)
    namespace: str = "global"


@dataclass
class AccessPolicy:
    """Access control policy for an agent."""

    agent_id: str
    read_namespaces: Set[str] = field(default_factory=lambda: {"global"})
    write_namespaces: Set[str] = field(default_factory=lambda: {"global"})


class ContextManager:
    """Shared memory store with namespace-based isolation."""

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, ContextEntry]] = {"global": {}}
        self._policies: Dict[str, AccessPolicy] = {}
        self._history: List[ContextEntry] = []

    def register_agent(self, agent_id: str, policy: Optional[AccessPolicy] = None) -> None:
        """Register an agent with an access policy."""
        if policy is None:
            policy = AccessPolicy(agent_id=agent_id)
        self._policies[agent_id] = policy
        # Ensure namespaces exist
        for ns in policy.read_namespaces | policy.write_namespaces:
            if ns not in self._store:
                self._store[ns] = {}

    def _check_read(self, agent_id: str, namespace: str) -> None:
        if agent_id in self._policies:
            if namespace not in self._policies[agent_id].read_namespaces:
                raise PermissionError(
                    f"Agent '{agent_id}' cannot read from namespace '{namespace}'"
                )

    def _check_write(self, agent_id: str, namespace: str) -> None:
        if agent_id in self._policies:
            if namespace not in self._policies[agent_id].write_namespaces:
                raise PermissionError(
                    f"Agent '{agent_id}' cannot write to namespace '{namespace}'"
                )

    def write(self, agent_id: str, key: str, value: Any, namespace: str = "global") -> None:
        """Write a value to the context store."""
        self._check_write(agent_id, namespace)
        if namespace not in self._store:
            self._store[namespace] = {}
        entry = ContextEntry(
            key=key, value=value, written_by=agent_id, namespace=namespace
        )
        self._store[namespace][key] = entry
        self._history.append(entry)

    def read(self, agent_id: str, key: str, namespace: str = "global") -> Any:
        """Read a value from the context store."""
        self._check_read(agent_id, namespace)
        if namespace not in self._store or key not in self._store[namespace]:
            raise KeyError(f"Key '{key}' not found in namespace '{namespace}'")
        return self._store[namespace][key].value

    def read_all(self, agent_id: str, namespace: str = "global") -> Dict[str, Any]:
        """Read all key-value pairs from a namespace."""
        self._check_read(agent_id, namespace)
        if namespace not in self._store:
            return {}
        return {k: v.value for k, v in self._store[namespace].items()}

    def exists(self, key: str, namespace: str = "global") -> bool:
        return namespace in self._store and key in self._store[namespace]

    def delete(self, agent_id: str, key: str, namespace: str = "global") -> None:
        """Delete a key from the context store."""
        self._check_write(agent_id, namespace)
        if namespace not in self._store or key not in self._store[namespace]:
            raise KeyError(f"Key '{key}' not found in namespace '{namespace}'")
        del self._store[namespace][key]

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Return a deep copy of the entire context store."""
        result = {}
        for ns, entries in self._store.items():
            result[ns] = {k: copy.deepcopy(v.value) for k, v in entries.items()}
        return result

    def get_history(self, agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get write history, optionally filtered by agent."""
        entries = self._history
        if agent_id:
            entries = [e for e in entries if e.written_by == agent_id]
        return [
            {
                "key": e.key,
                "namespace": e.namespace,
                "written_by": e.written_by,
                "timestamp": e.timestamp,
            }
            for e in entries
        ]

    @property
    def namespaces(self) -> List[str]:
        return list(self._store.keys())

    def create_scoped_view(self, agent_id: str) -> "ScopedContextView":
        """Create an isolated view for an agent based on its policy."""
        return ScopedContextView(self, agent_id)


class ScopedContextView:
    """An isolated view of the context for a specific agent."""

    def __init__(self, manager: ContextManager, agent_id: str) -> None:
        self._manager = manager
        self._agent_id = agent_id

    def read(self, key: str, namespace: str = "global") -> Any:
        return self._manager.read(self._agent_id, key, namespace)

    def write(self, key: str, value: Any, namespace: str = "global") -> None:
        self._manager.write(self._agent_id, key, value, namespace)

    def read_all(self, namespace: str = "global") -> Dict[str, Any]:
        return self._manager.read_all(self._agent_id, namespace)
