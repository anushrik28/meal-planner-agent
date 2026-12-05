"""Observability, structured JSON logging, OpenTelemetry tracing, and PII redaction.

Implements AgentOps Rubric Criteria:
- Criterion 13: Structured JSON logging (zero print statements).
- Criterion 14: Explicit logging of intended action before execution vs. actual outcome after.
- Criterion 15: OpenTelemetry distributed tracing spans.
- Criterion 16: PII redaction scrubbing emails and phone numbers before saving logs or memory.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import io
import json
import logging
import re
import time
from typing import Any, Iterator
import uuid

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

# Compiled regex patterns for PII scrubbing (emails, phone numbers, SSNs, payment cards)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def redact_pii(value: Any) -> Any:
    """Recursively scrub PII (emails, phone numbers, SSNs, cards) from strings and collections.

    Must be called before persisting any payload to structured logs, session state,
    or consolidated long-term memory.

    Args:
        value: Arbitrary string, dictionary, list, tuple, or primitive value.

    Returns:
        A sanitized copy of ``value`` with sensitive tokens replaced by redaction markers.
    """
    if isinstance(value, str):
        sanitized = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", value)
        sanitized = _SSN_PATTERN.sub("[REDACTED_SSN]", sanitized)
        sanitized = _PHONE_PATTERN.sub("[REDACTED_PHONE]", sanitized)
        sanitized = _CARD_PATTERN.sub("[REDACTED_CARD]", sanitized)
        return sanitized
    if isinstance(value, dict):
        return {str(k): redact_pii(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_pii(item) for item in value)
    return value


# OpenTelemetry global provider & in-memory exporter for deterministic verification
_SPAN_EXPORTER = InMemorySpanExporter()
_TRACER_PROVIDER = TracerProvider(
    resource=Resource.create(
        {
            "service.name": "synthetic-meal-planner-concierge",
            "service.version": "1.0.0",
            "deployment.environment": "synthetic-dev",
        }
    )
)
_TRACER_PROVIDER.add_span_processor(SimpleSpanProcessor(_SPAN_EXPORTER))
trace.set_tracer_provider(_TRACER_PROVIDER)


def configure_tracing(service_name: str = "synthetic-meal-planner-concierge") -> trace.Tracer:
    """Return an OpenTelemetry tracer bound to the synthetic ADK service provider.

    Args:
        service_name: Logical instrumentation scope name for emitted spans.

    Returns:
        Configured OpenTelemetry ``Tracer`` instance.
    """
    return _TRACER_PROVIDER.get_tracer(service_name)


def get_recorded_spans() -> tuple[ReadableSpan, ...]:
    """Return all finished OpenTelemetry spans captured by the in-memory exporter."""
    return _SPAN_EXPORTER.get_finished_spans()


def clear_recorded_spans() -> None:
    """Clear all finished OpenTelemetry spans in the in-memory exporter."""
    _SPAN_EXPORTER.clear()


@contextmanager
def traced_span(
    span_name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[trace.Span]:
    """Create an OpenTelemetry distributed tracing span with automatic PII-safe attributes.

    Args:
        span_name: Hierarchical operation name (e.g., ``tool.search_recipes_catalog``).
        attributes: Optional key-value metadata attached to the span after PII redaction.

    Yields:
        Active OpenTelemetry ``Span`` object.
    """
    tracer = configure_tracing()
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            safe_attrs = redact_pii(attributes)
            for key, val in safe_attrs.items():
                if isinstance(val, (bool, int, float, str)):
                    span.set_attribute(key, val)
                else:
                    span.set_attribute(key, json.dumps(val, default=str))
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(redact_pii(str(exc)))))
            raise


class JsonStructuredFormatter(logging.Formatter):
    """Formats Python log records into single-line structured JSON with PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        current_span = trace.get_current_span()
        span_ctx = current_span.get_span_context() if current_span else None
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else None
        )
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx and span_ctx.is_valid
            else None
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
            "trace_id": trace_id,
            "span_id": span_id,
        }
        structured_data = getattr(record, "structured_data", None)
        if isinstance(structured_data, dict):
            payload.update(redact_pii(structured_data))

        return json.dumps(payload, default=str, sort_keys=True)


# In-memory ring buffer so automated tests and runtime audits can inspect JSON log lines
_LOG_STREAM = io.StringIO()


def get_structured_logger(name: str = "meal_planner_agent") -> logging.Logger:
    """Return a structured JSON logger with zero stdout print usage.

    Args:
        name: Logger namespace.

    Returns:
        Configured ``logging.Logger`` emitting PII-scrubbed JSON records.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        stream_handler = logging.StreamHandler(_LOG_STREAM)
        stream_handler.setFormatter(JsonStructuredFormatter())
        logger.addHandler(stream_handler)
    return logger


def get_captured_json_logs() -> list[dict[str, Any]]:
    """Parse and return all structured JSON log entries emitted in this process."""
    raw_content = _LOG_STREAM.getvalue().strip()
    if not raw_content:
        return []
    return [json.loads(line) for line in raw_content.splitlines() if line.strip()]


def clear_captured_json_logs() -> None:
    """Reset the in-memory structured JSON log buffer."""
    _LOG_STREAM.seek(0)
    _LOG_STREAM.truncate(0)


def log_intended_action(
    *,
    actor: str,
    action_name: str,
    planned_inputs: dict[str, Any],
    correlation_id: str | None = None,
) -> str:
    """Explicitly log an agent or tool's intended action BEFORE execution.

    Args:
        actor: Name of the ADK agent, callback, or subsystem initiating execution.
        action_name: Specific verb-noun tool or step name about to execute.
        planned_inputs: Input arguments prior to execution (automatically PII-redacted).
        correlation_id: Optional correlation identifier linking intent to outcome.

    Returns:
        Correlation ID string to pass into ``log_actual_outcome``.
    """
    cid = correlation_id or str(uuid.uuid4())
    logger = get_structured_logger()
    logger.info(
        f"Intended action queued: {action_name}",
        extra={
            "structured_data": {
                "event_type": "ACTION_AUDIT",
                "phase": "INTENDED_ACTION",
                "correlation_id": cid,
                "actor": actor,
                "action_name": action_name,
                "planned_inputs": redact_pii(planned_inputs),
            }
        },
    )
    return cid


def log_actual_outcome(
    *,
    actor: str,
    action_name: str,
    correlation_id: str,
    status: str,
    actual_result: dict[str, Any],
    duration_ms: float | None = None,
) -> None:
    """Explicitly log the actual outcome AFTER execution linked to the intended action.

    Args:
        actor: Name of the ADK agent, callback, or subsystem completing execution.
        action_name: Specific verb-noun tool or step name that completed.
        correlation_id: Correlation ID returned by ``log_intended_action``.
        status: Execution result classification (e.g., ``SUCCESS``, ``RECOVERABLE_ERROR``, ``PAUSED_HITL``).
        actual_result: Output payload or error metadata (automatically PII-redacted).
        duration_ms: Optional wall-clock execution duration in milliseconds.
    """
    logger = get_structured_logger()
    data: dict[str, Any] = {
        "event_type": "ACTION_AUDIT",
        "phase": "ACTUAL_OUTCOME",
        "correlation_id": correlation_id,
        "actor": actor,
        "action_name": action_name,
        "status": status,
        "actual_result": redact_pii(actual_result),
    }
    if duration_ms is not None:
        data["duration_ms"] = round(duration_ms, 3)

    logger.info(
        f"Actual outcome recorded: {action_name} ({status})",
        extra={"structured_data": data},
    )


@contextmanager
def audited_execution(
    *,
    actor: str,
    action_name: str,
    planned_inputs: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Context manager combining OpenTelemetry span + before/after intent/outcome JSON logs.

    Args:
        actor: Executing component or agent name.
        action_name: Verb-noun operation name.
        planned_inputs: Sanitized input parameters.

    Yields:
        Mutable outcome dictionary that callers populate with ``status`` and ``result``.
    """
    start_ts = time.perf_counter()
    cid = str(uuid.uuid4())
    outcome_holder: dict[str, Any] = {
        "correlation_id": cid,
        "status": "SUCCESS",
        "result": {},
    }
    with traced_span(
        f"{actor}.{action_name}",
        attributes={
            "agentops.actor": actor,
            "agentops.action": action_name,
            "agentops.correlation_id": cid,
        },
    ) as span:
        log_intended_action(
            actor=actor,
            action_name=action_name,
            planned_inputs=planned_inputs,
            correlation_id=cid,
        )
        try:
            yield outcome_holder
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            span.set_attribute("agentops.outcome", str(outcome_holder["status"]))
            log_actual_outcome(
                actor=actor,
                action_name=action_name,
                correlation_id=cid,
                status=str(outcome_holder["status"]),
                actual_result=outcome_holder.get("result", {}),
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            span.set_attribute("agentops.outcome", "UNHANDLED_EXCEPTION")
            log_actual_outcome(
                actor=actor,
                action_name=action_name,
                correlation_id=cid,
                status="UNHANDLED_EXCEPTION",
                actual_result={"error": str(exc)},
                duration_ms=elapsed_ms,
            )
            raise
