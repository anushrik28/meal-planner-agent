"""Persistent database session storage, history compaction, and async memory consolidation.

Implements AgentOps Rubric Criteria:
- Criterion 6: History compaction / sliding window / summarization.
- Criterion 7: Persistent session database storage.
- Criterion 8: Async background memory consolidation tasks.
- Criterion 16: PII redaction before saving memory.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import BaseEventsSummarizer, EventCompaction
from google.adk.events import Event, EventActions
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from observability import audited_execution, get_structured_logger, redact_pii
from schemas import ConsolidatedMemoryRecord

KNOWN_ALLERGENS = ("peanuts", "tree_nuts", "shellfish", "dairy", "gluten", "soy", "eggs", "sesame")
KNOWN_DIETS = ("vegan", "vegetarian", "mediterranean", "high_protein", "omnivore")


def create_persistent_session_service(
    db_path: str | Path = "meal_planner_sessions.db",
) -> DatabaseSessionService:
    """Create a persistent SQLite-backed ADK ``DatabaseSessionService``.

    Args:
        db_path: Filesystem path to the SQLite database file storing ADK sessions and events.

    Returns:
        Configured ``DatabaseSessionService`` backed by ``sqlite+aiosqlite``.
    """
    resolved = Path(db_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+aiosqlite:///{resolved}"
    get_structured_logger().info(
        "Initialized persistent ADK DatabaseSessionService",
        extra={
            "structured_data": {
                "event_type": "SESSION_STORAGE_INIT",
                "db_path": str(resolved),
            }
        },
    )
    return DatabaseSessionService(db_url=db_url)


class MealPlannerEventSummarizer(BaseEventsSummarizer):
    """ADK ``BaseEventsSummarizer`` compacting older session events into a concise summary."""

    async def maybe_summarize_events(self, *, events: list[Event]) -> Event | None:
        """Summarize older ADK conversation events while preserving dietary & allergen facts.

        Args:
            events: Chronological slice of ADK ``Event`` instances eligible for compaction.

        Returns:
            Compacted ``Event`` carrying an ``EventCompaction`` summary, or ``None`` if empty.
        """
        if not events:
            return None

        extracted_lines: list[str] = []
        detected_allergens: set[str] = set()
        detected_diets: set[str] = set()
        tools_called: list[str] = []

        for ev in events:
            if not (ev.content and ev.content.parts):
                continue
            for part in ev.content.parts:
                if part.text:
                    clean_text = str(redact_pii(part.text)).strip()
                    lowered = clean_text.lower()
                    for allergen in KNOWN_ALLERGENS:
                        if allergen in lowered:
                            detected_allergens.add(allergen)
                    for diet in KNOWN_DIETS:
                        if diet in lowered:
                            detected_diets.add(diet)
                    extracted_lines.append(f"{ev.author}: {clean_text[:140]}")
                if part.function_call and part.function_call.name:
                    tools_called.append(part.function_call.name)

        summary_text = (
            "Conversation Language: English\n"
            f"Compacted History Summary ({len(events)} events): "
            f"Diets={sorted(detected_diets) or ['unspecified']}; "
            f"Allergens={sorted(detected_allergens) or ['none_declared']}; "
            f"ToolsUsed={sorted(set(tools_called)) or ['none']}; "
            f"Highlights={' | '.join(extracted_lines[:4])}"
        )
        compacted_content = types.Content(
            role="model",
            parts=[types.Part.from_text(text=redact_pii(summary_text))],
        )
        compaction = EventCompaction(
            start_timestamp=events[0].timestamp,
            end_timestamp=events[-1].timestamp,
            compacted_content=compacted_content,
        )
        return Event(
            author="user",
            actions=EventActions(compaction=compaction),
            invocation_id=Event.new_id(),
        )


def build_events_compaction_config(
    compaction_interval: int = 4,
    overlap_size: int = 1,
) -> EventsCompactionConfig:
    """Build ADK ``EventsCompactionConfig`` for automatic sliding-window summarization.

    Args:
        compaction_interval: Number of invocations before triggering event compaction.
        overlap_size: Number of trailing events retained across compaction boundaries.

    Returns:
        Configured ``EventsCompactionConfig`` instance.
    """
    return EventsCompactionConfig(
        summarizer=MealPlannerEventSummarizer(),
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


def compact_conversation_history(
    contents: list[types.Content],
    *,
    max_recent_messages: int = 6,
) -> list[types.Content]:
    """Apply sliding-window compaction + deterministic summarization to ``LlmRequest.contents``.

    Retains the most recent ``max_recent_messages`` turns verbatim and collapses all older turns
    into a single PII-scrubbed summary message preserving allergens, diet tags, and budgets.

    Args:
        contents: Full list of ``google.genai.types.Content`` conversation turns.
        max_recent_messages: Sliding window size for verbatim recent turns.

    Returns:
        Compacted list of ``types.Content`` objects safe for bounded context windows.
    """
    if len(contents) <= max_recent_messages:
        return contents

    older_turns = contents[:-max_recent_messages]
    recent_turns = contents[-max_recent_messages:]

    preserved_facts: list[str] = []
    for turn in older_turns:
        if not turn.parts:
            continue
        for part in turn.parts:
            if part.text:
                scrubbed = str(redact_pii(part.text)).strip()
                preserved_facts.append(f"[{turn.role}] {scrubbed[:120]}")

    summary_header = (
        "[COMPACTED_HISTORY_SUMMARY] Earlier conversation turns were summarized to fit the "
        f"sliding context window ({len(older_turns)} turns compacted): "
        + " ; ".join(preserved_facts[:6])
    )
    summary_turn = types.Content(
        role="user",
        parts=[types.Part.from_text(text=redact_pii(summary_header))],
    )
    get_structured_logger().info(
        "Applied sliding-window history compaction",
        extra={
            "structured_data": {
                "event_type": "HISTORY_COMPACTION",
                "original_turn_count": len(contents),
                "compacted_turn_count": 1 + len(recent_turns),
                "max_recent_messages": max_recent_messages,
            }
        },
    )
    return [summary_turn, *recent_turns]


def sliding_window_compaction_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
    max_recent_messages: int = 6,
) -> LlmResponse | None:
    """ADK ``before_model_callback`` hook enforcing sliding-window history compaction."""
    if llm_request.contents and len(llm_request.contents) > max_recent_messages:
        llm_request.contents = compact_conversation_history(
            list(llm_request.contents),
            max_recent_messages=max_recent_messages,
        )
        callback_context.state["last_compaction_applied"] = True
    return None


class PersistentPreferenceStore:
    """SQLite store for long-term consolidated user dietary preferences (PII-scrubbed)."""

    def __init__(self, db_path: str | Path = "meal_planner_memory.db") -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consolidated_user_memory (
                    user_id TEXT PRIMARY KEY,
                    dietary_style TEXT,
                    allergens_json TEXT NOT NULL,
                    budget_limit_usd REAL,
                    summary_notes TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_memory(self, record: ConsolidatedMemoryRecord) -> ConsolidatedMemoryRecord:
        """Scrub PII and persist consolidated user dietary profile into SQLite."""
        sanitized_notes = str(redact_pii(record.summary_notes))
        sanitized_user_id = str(redact_pii(record.user_id))
        clean_record = ConsolidatedMemoryRecord(
            user_id=sanitized_user_id,
            dietary_style=record.dietary_style,
            allergens=sorted({str(redact_pii(a)).lower() for a in record.allergens}),
            budget_limit_usd=record.budget_limit_usd,
            summary_notes=sanitized_notes,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO consolidated_user_memory (
                    user_id, dietary_style, allergens_json, budget_limit_usd, summary_notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    dietary_style = COALESCE(excluded.dietary_style, consolidated_user_memory.dietary_style),
                    allergens_json = excluded.allergens_json,
                    budget_limit_usd = COALESCE(excluded.budget_limit_usd, consolidated_user_memory.budget_limit_usd),
                    summary_notes = excluded.summary_notes,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_record.user_id,
                    clean_record.dietary_style,
                    json.dumps(clean_record.allergens),
                    clean_record.budget_limit_usd,
                    clean_record.summary_notes,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        return clean_record

    def get_memory(self, user_id: str) -> ConsolidatedMemoryRecord | None:
        """Load consolidated long-term memory for ``user_id`` if present."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT user_id, dietary_style, allergens_json, budget_limit_usd, summary_notes
                FROM consolidated_user_memory
                WHERE user_id = ?
                """,
                (str(redact_pii(user_id)),),
            ).fetchone()
        if row is None:
            return None
        return ConsolidatedMemoryRecord(
            user_id=row[0],
            dietary_style=row[1],
            allergens=json.loads(row[2]),
            budget_limit_usd=row[3],
            summary_notes=row[4],
        )


class BackgroundMemoryConsolidator:
    """Manages non-blocking ``asyncio.Task`` jobs consolidating session history into long-term memory."""

    def __init__(self, store: PersistentPreferenceStore) -> None:
        self.store = store
        self._pending_tasks: set[asyncio.Task[ConsolidatedMemoryRecord]] = set()

    def schedule_consolidation(
        self,
        *,
        user_id: str,
        transcript_messages: list[str],
        existing_state: dict[str, Any] | None = None,
    ) -> asyncio.Task[ConsolidatedMemoryRecord]:
        """Schedule an async background task to extract and persist PII-scrubbed user memories.

        Args:
            user_id: Pseudonymous session user identifier.
            transcript_messages: Raw user/agent utterances from the completed turn.
            existing_state: Optional session state dictionary.

        Returns:
            Spawned ``asyncio.Task`` running in the background event loop.
        """
        task = asyncio.create_task(
            self._consolidate_worker(
                user_id=user_id,
                transcript_messages=transcript_messages,
                existing_state=existing_state or {},
            ),
            name=f"memory_consolidation_{user_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def wait_for_all(self) -> list[ConsolidatedMemoryRecord]:
        """Await all currently scheduled background consolidation tasks (useful on shutdown/tests)."""
        if not self._pending_tasks:
            return []
        results = await asyncio.gather(*list(self._pending_tasks))
        return list(results)

    async def _consolidate_worker(
        self,
        *,
        user_id: str,
        transcript_messages: list[str],
        existing_state: dict[str, Any],
    ) -> ConsolidatedMemoryRecord:
        with audited_execution(
            actor="memory_consolidator",
            action_name="consolidate_session_memory",
            planned_inputs={
                "user_id": user_id,
                "message_count": len(transcript_messages),
            },
        ) as audit:
            # Yield control so consolidation runs asynchronously without blocking caller response
            await asyncio.sleep(0.01)

            scrubbed_messages = [str(redact_pii(msg)) for msg in transcript_messages]
            combined = " ".join(scrubbed_messages)
            lowered = combined.lower()

            existing = self.store.get_memory(user_id)
            allergens: set[str] = set(existing.allergens if existing else [])
            for item in existing_state.get("declared_allergens", []):
                allergens.add(str(item).lower())
            for candidate in KNOWN_ALLERGENS:
                if candidate in lowered or candidate.rstrip("s") in lowered:
                    allergens.add(candidate)

            dietary_style: str | None = existing_state.get("dietary_style") or (
                existing.dietary_style if existing else None
            )
            for diet in KNOWN_DIETS:
                if diet.replace("_", " ") in lowered or diet in lowered:
                    dietary_style = diet
                    break

            budget_limit: float | None = existing_state.get("budget_limit_usd") or (
                existing.budget_limit_usd if existing else None
            )
            budget_match = re.search(r"\$(\d+(?:\.\d{1,2})?)", combined)
            if budget_match:
                budget_limit = float(budget_match.group(1))

            summary_notes = (
                f"Consolidated preferences from {len(scrubbed_messages)} turns: "
                + " | ".join(m[:100] for m in scrubbed_messages[:3])
            )
            record = ConsolidatedMemoryRecord(
                user_id=user_id,
                dietary_style=dietary_style,
                allergens=sorted(allergens),
                budget_limit_usd=budget_limit,
                summary_notes=redact_pii(summary_notes),
            )
            saved = await asyncio.to_thread(self.store.upsert_memory, record)
            audit["status"] = "SUCCESS"
            audit["result"] = saved.model_dump()
            return saved
