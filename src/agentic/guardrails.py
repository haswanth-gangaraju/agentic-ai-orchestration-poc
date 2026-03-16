"""Guardrails - safety checks, PII detection, token budget enforcement.

Demonstrates:
- Input/output validation pipeline
- PII detection with regex patterns
- Token budget tracking and enforcement
- Content safety classification
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class ValidationResult(Enum):
    PASS = "pass"
    WARN = "warn"
    BLOCK = "block"


@dataclass
class GuardrailCheck:
    """Result of a single guardrail check."""

    check_name: str
    result: ValidationResult
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardrailReport:
    """Aggregated report from all guardrail checks."""

    checks: List[GuardrailCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.result != ValidationResult.BLOCK for c in self.checks)

    @property
    def has_warnings(self) -> bool:
        return any(c.result == ValidationResult.WARN for c in self.checks)

    @property
    def blocked_checks(self) -> List[GuardrailCheck]:
        return [c for c in self.checks if c.result == ValidationResult.BLOCK]

    @property
    def warning_checks(self) -> List[GuardrailCheck]:
        return [c for c in self.checks if c.result == ValidationResult.WARN]

    def summary(self) -> str:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c.result == ValidationResult.PASS)
        warned = sum(1 for c in self.checks if c.result == ValidationResult.WARN)
        blocked = sum(1 for c in self.checks if c.result == ValidationResult.BLOCK)
        return f"Guardrails: {passed}/{total} passed, {warned} warnings, {blocked} blocked"


# --- PII Detection ---

PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "credit_card": re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
    "ip_address": re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
}


def detect_pii(text: str) -> Dict[str, List[str]]:
    """Detect PII patterns in text. Returns dict of type -> matched strings."""
    found: Dict[str, List[str]] = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[pii_type] = matches
    return found


def redact_pii(text: str) -> str:
    """Replace detected PII with redaction markers."""
    result = text
    for pii_type, pattern in PII_PATTERNS.items():
        result = pattern.sub(f"[REDACTED_{pii_type.upper()}]", result)
    return result


# --- Token Budget ---

class TokenBudget:
    """Track and enforce token usage budgets."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self._used: int = 0
        self._history: List[Tuple[str, int]] = []

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self._used)

    @property
    def utilization(self) -> float:
        if self.max_tokens == 0:
            return 1.0
        return self._used / self.max_tokens

    def consume(self, tokens: int, label: str = "unknown") -> bool:
        """Consume tokens. Returns True if within budget, False if would exceed."""
        if self._used + tokens > self.max_tokens:
            return False
        self._used += tokens
        self._history.append((label, tokens))
        return True

    def can_afford(self, tokens: int) -> bool:
        return self._used + tokens <= self.max_tokens

    def reset(self) -> None:
        self._used = 0
        self._history.clear()

    @property
    def history(self) -> List[Tuple[str, int]]:
        return list(self._history)


# --- Content Safety ---

UNSAFE_PATTERNS = [
    re.compile(r"\b(how to (?:make|build|create) (?:a )?(bomb|weapon|explosive))\b", re.I),
    re.compile(r"\b(hack(?:ing)?\s+(?:into|password|account))\b", re.I),
    re.compile(r"\b(steal(?:ing)?\s+(?:identity|credit card|password))\b", re.I),
]


def check_content_safety(text: str) -> Tuple[bool, List[str]]:
    """Check text for unsafe content patterns. Returns (is_safe, matched_patterns)."""
    matches = []
    for pattern in UNSAFE_PATTERNS:
        found = pattern.findall(text)
        if found:
            for f in found:
                match_str = f if isinstance(f, str) else f[0]
                matches.append(match_str)
    return len(matches) == 0, matches


# --- Guardrail Pipeline ---

class GuardrailPipeline:
    """Composable pipeline of guardrail checks."""

    def __init__(self) -> None:
        self._input_checks: List[Callable[[str], GuardrailCheck]] = []
        self._output_checks: List[Callable[[str], GuardrailCheck]] = []
        self._token_budget: Optional[TokenBudget] = None

    def set_token_budget(self, max_tokens: int) -> None:
        self._token_budget = TokenBudget(max_tokens)

    @property
    def token_budget(self) -> Optional[TokenBudget]:
        return self._token_budget

    def add_input_check(self, check_fn: Callable[[str], GuardrailCheck]) -> None:
        self._input_checks.append(check_fn)

    def add_output_check(self, check_fn: Callable[[str], GuardrailCheck]) -> None:
        self._output_checks.append(check_fn)

    def validate_input(self, text: str) -> GuardrailReport:
        report = GuardrailReport()
        for check_fn in self._input_checks:
            report.checks.append(check_fn(text))
        return report

    def validate_output(self, text: str) -> GuardrailReport:
        report = GuardrailReport()
        for check_fn in self._output_checks:
            report.checks.append(check_fn(text))
        return report

    def check_token_budget(self, tokens: int, label: str = "unknown") -> GuardrailCheck:
        if self._token_budget is None:
            return GuardrailCheck("token_budget", ValidationResult.PASS, "No budget set")
        if self._token_budget.can_afford(tokens):
            self._token_budget.consume(tokens, label)
            return GuardrailCheck(
                "token_budget",
                ValidationResult.PASS,
                f"Budget OK: {self._token_budget.used}/{self._token_budget.max_tokens}",
            )
        return GuardrailCheck(
            "token_budget",
            ValidationResult.BLOCK,
            f"Budget exceeded: need {tokens}, remaining {self._token_budget.remaining}",
        )


def create_default_pipeline() -> GuardrailPipeline:
    """Create a pipeline with standard safety checks."""
    pipeline = GuardrailPipeline()
    pipeline.set_token_budget(100_000)

    def pii_check(text: str) -> GuardrailCheck:
        found = detect_pii(text)
        if not found:
            return GuardrailCheck("pii_detection", ValidationResult.PASS, "No PII detected")
        types = list(found.keys())
        return GuardrailCheck(
            "pii_detection",
            ValidationResult.WARN,
            f"PII detected: {', '.join(types)}",
            details={"pii_types": types, "count": sum(len(v) for v in found.values())},
        )

    def safety_check(text: str) -> GuardrailCheck:
        is_safe, matches = check_content_safety(text)
        if is_safe:
            return GuardrailCheck("content_safety", ValidationResult.PASS, "Content is safe")
        return GuardrailCheck(
            "content_safety",
            ValidationResult.BLOCK,
            f"Unsafe content detected: {len(matches)} pattern(s)",
            details={"matches": matches},
        )

    def length_check(text: str) -> GuardrailCheck:
        if len(text) > 50_000:
            return GuardrailCheck(
                "input_length", ValidationResult.BLOCK,
                f"Input too long: {len(text)} chars (max 50000)"
            )
        if len(text) > 10_000:
            return GuardrailCheck(
                "input_length", ValidationResult.WARN,
                f"Input is large: {len(text)} chars"
            )
        return GuardrailCheck("input_length", ValidationResult.PASS, "Input length OK")

    pipeline.add_input_check(pii_check)
    pipeline.add_input_check(safety_check)
    pipeline.add_input_check(length_check)
    pipeline.add_output_check(pii_check)
    pipeline.add_output_check(safety_check)

    return pipeline
