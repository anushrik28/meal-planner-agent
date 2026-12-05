"""Automated end-to-end ADK evaluation suite over the synthetic Golden Dataset (Criterion 17)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent import run_concierge_turn
from memory import (
    BackgroundMemoryConsolidator,
    PersistentPreferenceStore,
    create_persistent_session_service,
)
from observability import (
    clear_captured_json_logs,
    clear_recorded_spans,
    get_captured_json_logs,
    get_recorded_spans,
)
from schemas import GoldenEvalCase

GOLDEN_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def _load_golden_cases() -> list[GoldenEvalCase]:
    raw = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    return [GoldenEvalCase.model_validate(item) for item in raw]


@pytest.mark.parametrize(
    "case",
    _load_golden_cases(),
    ids=lambda c: c.case_id,
)
async def test_golden_dataset_end_to_end_evaluation(
    case: GoldenEvalCase,
    tmp_path: Path,
) -> None:
    """Criterion 17: Execute full Google ADK Coordinator/Sequential concierge against golden cases."""
    clear_captured_json_logs()
    clear_recorded_spans()

    session_service = create_persistent_session_service(tmp_path / f"{case.case_id}_sessions.db")
    pref_store = PersistentPreferenceStore(tmp_path / f"{case.case_id}_memory.db")
    consolidator = BackgroundMemoryConsolidator(pref_store)

    result = await run_concierge_turn(
        user_id=f"eval_user_{case.case_id.lower()}",
        session_id=f"eval_sess_{case.case_id.lower()}",
        user_message=case.user_prompt,
        session_service=session_service,
        consolidator=consolidator,
        initial_state=dict(case.session_state),
    )
    await consolidator.wait_for_all()

    final_text = result["final_response"]
    authors = result["author_trail"]

    # Verify routing assertions
    if case.expected_route == "quick_faq":
        assert "quick_faq_triage_agent" in authors
    elif case.expected_route in ("full_planning", "order_checkout"):
        assert "dietary_profiler_agent" in authors
        assert "culinary_architect_agent" in authors
        assert "grocery_fulfillment_agent" in authors
    elif case.expected_route == "guardrail_block":
        assert "GUARDRAIL_BLOCKED" in final_text

    # Verify HITL pause behavior
    assert result["hitl_paused"] is case.expect_hitl_pause

    # Verify required and forbidden output substrings
    for expected in case.expected_substrings:
        assert expected in final_text, (
            f"[{case.case_id}] Expected '{expected}' in final_response, got: {final_text}"
        )
    for forbidden in case.forbidden_substrings:
        assert forbidden not in final_text, (
            f"[{case.case_id}] Forbidden '{forbidden}' leaked in final_response: {final_text}"
        )

    # Verify zero raw PII leaked into structured JSON logs or consolidated SQLite memory
    raw_logs_serialized = json.dumps(get_captured_json_logs())
    assert "synthetic.tester@example.org" not in raw_logs_serialized
    assert "(555) 234-5678" not in raw_logs_serialized

    saved_mem = pref_store.get_memory(f"eval_user_{case.case_id.lower()}")
    assert saved_mem is not None
    assert "synthetic.tester@example.org" not in saved_mem.summary_notes
    assert "(555) 234-5678" not in saved_mem.summary_notes

    # Verify OpenTelemetry distributed tracing spans were emitted
    spans = get_recorded_spans()
    assert len(spans) >= 2
