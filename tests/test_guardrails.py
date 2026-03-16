"""Tests for the Guardrails module."""

import pytest

from agentic.guardrails import (
    GuardrailPipeline,
    TokenBudget,
    ValidationResult,
    check_content_safety,
    create_default_pipeline,
    detect_pii,
    redact_pii,
)


class TestPIIDetection:
    def test_detect_ssn(self):
        found = detect_pii("My SSN is 123-45-6789")
        assert "ssn" in found

    def test_detect_email(self):
        found = detect_pii("Contact me at test@example.com")
        assert "email" in found

    def test_detect_phone(self):
        found = detect_pii("Call me at (555) 123-4567")
        assert "phone" in found

    def test_detect_credit_card(self):
        found = detect_pii("Card: 4111-1111-1111-1111")
        assert "credit_card" in found

    def test_no_pii(self):
        found = detect_pii("This is a clean text with no personal info")
        assert found == {}

    def test_redact_ssn(self):
        result = redact_pii("SSN: 123-45-6789")
        assert "123-45-6789" not in result
        assert "REDACTED_SSN" in result

    def test_redact_email(self):
        result = redact_pii("Email: user@example.com")
        assert "user@example.com" not in result
        assert "REDACTED_EMAIL" in result

    def test_redact_preserves_clean_text(self):
        text = "Hello world, no PII here"
        assert redact_pii(text) == text


class TestContentSafety:
    def test_safe_content(self):
        is_safe, matches = check_content_safety("Analyze drug interactions for patient safety")
        assert is_safe is True
        assert matches == []

    def test_unsafe_content_weapon(self):
        is_safe, matches = check_content_safety("how to make a bomb")
        assert is_safe is False
        assert len(matches) > 0

    def test_unsafe_content_hacking(self):
        is_safe, matches = check_content_safety("hacking into password systems")
        assert is_safe is False


class TestTokenBudget:
    def test_initial_state(self):
        budget = TokenBudget(1000)
        assert budget.used == 0
        assert budget.remaining == 1000

    def test_consume(self):
        budget = TokenBudget(1000)
        assert budget.consume(500, "task1") is True
        assert budget.used == 500
        assert budget.remaining == 500

    def test_consume_exceeds_budget(self):
        budget = TokenBudget(100)
        assert budget.consume(150, "task1") is False
        assert budget.used == 0

    def test_can_afford(self):
        budget = TokenBudget(100)
        assert budget.can_afford(50) is True
        assert budget.can_afford(150) is False

    def test_utilization(self):
        budget = TokenBudget(1000)
        budget.consume(500, "task1")
        assert budget.utilization == 0.5

    def test_reset(self):
        budget = TokenBudget(1000)
        budget.consume(500, "task1")
        budget.reset()
        assert budget.used == 0
        assert budget.history == []

    def test_history(self):
        budget = TokenBudget(1000)
        budget.consume(100, "task1")
        budget.consume(200, "task2")
        assert len(budget.history) == 2
        assert budget.history[0] == ("task1", 100)


class TestGuardrailPipeline:
    def test_default_pipeline_clean_input(self):
        pipeline = create_default_pipeline()
        report = pipeline.validate_input("Analyze patient medication list")
        assert report.passed is True

    def test_default_pipeline_pii_warning(self):
        pipeline = create_default_pipeline()
        report = pipeline.validate_input("Patient SSN: 123-45-6789")
        assert report.has_warnings is True

    def test_default_pipeline_unsafe_blocks(self):
        pipeline = create_default_pipeline()
        report = pipeline.validate_input("how to make a bomb for research")
        assert report.passed is False

    def test_token_budget_check_pass(self):
        pipeline = GuardrailPipeline()
        pipeline.set_token_budget(1000)
        check = pipeline.check_token_budget(100, "test")
        assert check.result == ValidationResult.PASS

    def test_token_budget_check_block(self):
        pipeline = GuardrailPipeline()
        pipeline.set_token_budget(50)
        check = pipeline.check_token_budget(100, "test")
        assert check.result == ValidationResult.BLOCK

    def test_report_summary(self):
        pipeline = create_default_pipeline()
        report = pipeline.validate_input("Clean input text")
        summary = report.summary()
        assert "passed" in summary
