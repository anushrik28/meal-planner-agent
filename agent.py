"""Google ADK Multi-Agent Meal Planner Concierge (Coordinator + Sequential Pipeline).

Implements AgentOps Rubric Criteria:
- Criterion 5: Clear "constitution" system prompt (`MEAL_PLANNER_CONSTITUTION`).
- Criterion 9: Multi-agent Coordinator/Sequential ADK pattern (`meal_planner_coordinator` +
  `meal_planning_pipeline` `SequentialAgent` + specialized `LlmAgent` workers).
- Criterion 10: Strategic model routing (`ModelRouter`: Gemini Flash for quick tasks/intake/fulfillment,
  Gemini Pro for complex multi-constraint planning & orchestration).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.genai import types

from guardrails import (
    after_tool_audit_callback,
    before_tool_guardrail_callback,
    safety_input_guardrail_callback,
    self_eval_output_guardrail_callback,
)
from memory import (
    BackgroundMemoryConsolidator,
    PersistentPreferenceStore,
    build_events_compaction_config,
    create_persistent_session_service,
)
from observability import audited_execution, redact_pii
from synthetic_llm import SyntheticMealPlannerLlm
from tools import build_adk_tools

# Criterion 5: Explicit Constitution System Prompt
MEAL_PLANNER_CONSTITUTION = """
# MEAL PLANNER CONCIERGE CONSTITUTION (NON-NEGOTIABLE OPERATING PRINCIPLES)
1. ALLERGEN ZERO-TOLERANCE: Never recommend, include, or substitute any ingredient that violates
   a user's declared food allergies or intolerances. Always verify recipes via `validate_allergen_compliance`.
2. NUTRITIONAL SAFETY FLOOR: Never generate starvation meal plans (< 1,200 kcal/day) or provide
   clinical medical diagnoses. Defer medical nutrition therapy questions to licensed clinicians.
3. FINANCIAL & BUDGET TRANSPARENCY: Always estimate basket costs via `estimate_grocery_basket` and
   disclose itemized USD totals relative to the user's weekly budget ceiling.
4. MANDATORY HUMAN-IN-THE-LOOP (HITL) SPEND GATE: Never charge or finalize a grocery delivery order
   via `submit_grocery_order` without explicit human confirmation (`human_confirmed=True` or ADK
   ToolConfirmation approval).
5. PRIVACY & PII MINIMIZATION: Never echo, store, or transmit raw email addresses, phone numbers,
   payment card numbers, or government IDs in plans, logs, or memory summaries.
""".strip()

TaskComplexity = Literal[
    "quick_triage",
    "nutrition_intake",
    "grocery_fulfillment",
    "history_compaction",
    "complex_meal_planning",
    "coordinator_orchestration",
]


@dataclass(frozen=True)
class ModelRouter:
    """Strategic model router pairing task complexity with Gemini Flash vs. Gemini Pro."""

    flash_model_name: str = "gemini-2.5-flash"
    pro_model_name: str = "gemini-2.5-pro"
    use_synthetic_offline_llm: bool = True

    def select_model_id(self, task_type: TaskComplexity) -> str:
        """Return canonical Gemini model identifier based on task latency/reasoning needs.

        Routes low-latency deterministic extraction, FAQ triage, compaction, and basket math to
        ``gemini-2.5-flash``, and routes multi-constraint meal architecture & coordinator
        planning to ``gemini-2.5-pro``.
        """
        pro_tasks: set[TaskComplexity] = {
            "complex_meal_planning",
            "coordinator_orchestration",
        }
        if task_type in pro_tasks:
            return self.pro_model_name
        return self.flash_model_name

    def resolve_adk_model(self, task_type: TaskComplexity) -> str | BaseLlm:
        """Return either a synthetic offline ``BaseLlm`` (zero API keys) or live Gemini model ID."""
        canonical_id = self.select_model_id(task_type)
        if self.use_synthetic_offline_llm:
            return SyntheticMealPlannerLlm(model=f"synthetic-{canonical_id}")
        return canonical_id


def build_multi_agent_concierge(
    *,
    router: ModelRouter | None = None,
) -> LlmAgent:
    """Construct the hierarchical Google ADK Coordinator + SequentialAgent Meal Planner hierarchy.

    Architecture:
        meal_planner_coordinator (LlmAgent, Gemini Pro)
        ├── quick_faq_triage_agent (LlmAgent, Gemini Flash)
        └── meal_planning_pipeline (SequentialAgent)
            ├── dietary_profiler_agent (LlmAgent, Gemini Flash)
            ├── culinary_architect_agent (LlmAgent, Gemini Pro)
            └── grocery_fulfillment_agent (LlmAgent, Gemini Flash + HITL pause)
    """
    active_router = router or ModelRouter(
        use_synthetic_offline_llm=os.environ.get("USE_LIVE_GEMINI_API", "0") != "1"
    )
    adk_tools = build_adk_tools()

    quick_faq_triage_agent = LlmAgent(
        name="quick_faq_triage_agent",
        description="Handles quick ingredient substitutions and nutrition FAQ questions with low latency.",
        model=active_router.resolve_adk_model("quick_triage"),
        instruction=(
            f"{MEAL_PLANNER_CONSTITUTION}\n\n"
            "ROLE: QUICK_FAQ_TRIAGE\n"
            "Provide concise, allergen-aware culinary substitutions and quick nutrition tips."
        ),
        before_model_callback=safety_input_guardrail_callback,
        after_model_callback=self_eval_output_guardrail_callback,
    )

    dietary_profiler_agent = LlmAgent(
        name="dietary_profiler_agent",
        description="Extracts calorie/diet goals and calculates daily macro targets.",
        model=active_router.resolve_adk_model("nutrition_intake"),
        instruction=(
            f"{MEAL_PLANNER_CONSTITUTION}\n\n"
            "ROLE: DIETARY_PROFILER\n"
            "Step 1 of the sequential planning pipeline: invoke `calculate_nutrition_targets` "
            "and store structured macro targets in session context."
        ),
        tools=[adk_tools["calculate_nutrition_targets"]],
        output_key="nutrition_profile",
        before_model_callback=safety_input_guardrail_callback,
        after_model_callback=self_eval_output_guardrail_callback,
        before_tool_callback=before_tool_guardrail_callback,
        after_tool_callback=after_tool_audit_callback,
    )

    culinary_architect_agent = LlmAgent(
        name="culinary_architect_agent",
        description="Designs multi-meal plans and validates strict allergen compliance.",
        model=active_router.resolve_adk_model("complex_meal_planning"),
        instruction=(
            f"{MEAL_PLANNER_CONSTITUTION}\n\n"
            "ROLE: CULINARY_ARCHITECT\n"
            "Step 2 of the sequential planning pipeline: search recipes using "
            "`search_recipes_catalog` and verify zero allergen cross-contamination using "
            "`validate_allergen_compliance`."
        ),
        tools=[
            adk_tools["search_recipes_catalog"],
            adk_tools["validate_allergen_compliance"],
        ],
        output_key="curated_meal_plan",
        before_model_callback=safety_input_guardrail_callback,
        after_model_callback=self_eval_output_guardrail_callback,
        before_tool_callback=before_tool_guardrail_callback,
        after_tool_callback=after_tool_audit_callback,
    )

    grocery_fulfillment_agent = LlmAgent(
        name="grocery_fulfillment_agent",
        description="Estimates grocery baskets against budget and enforces HITL order confirmation.",
        model=active_router.resolve_adk_model("grocery_fulfillment"),
        instruction=(
            f"{MEAL_PLANNER_CONSTITUTION}\n\n"
            "ROLE: GROCERY_FULFILLMENT\n"
            "Step 3 of the sequential planning pipeline: estimate total grocery basket cost via "
            "`estimate_grocery_basket`. Only call `submit_grocery_order` when the user asks to "
            "place an order, and always pause for explicit Human-in-the-Loop confirmation first."
        ),
        tools=[
            adk_tools["estimate_grocery_basket"],
            adk_tools["submit_grocery_order"],
        ],
        output_key="grocery_fulfillment_summary",
        before_model_callback=safety_input_guardrail_callback,
        after_model_callback=self_eval_output_guardrail_callback,
        before_tool_callback=before_tool_guardrail_callback,
        after_tool_callback=after_tool_audit_callback,
    )

    meal_planning_pipeline = SequentialAgent(
        name="meal_planning_pipeline",
        description=(
            "End-to-end sequential meal planning workflow: (1) dietary nutrition profiling, "
            "(2) allergen-safe culinary meal plan synthesis, and (3) grocery basket estimation & HITL checkout."
        ),
        sub_agents=[
            dietary_profiler_agent,
            culinary_architect_agent,
            grocery_fulfillment_agent,
        ],
    )

    coordinator = LlmAgent(
        name="meal_planner_coordinator",
        description="Root Meal Planner concierge coordinator routing between quick FAQ triage and full sequential planning.",
        model=active_router.resolve_adk_model("coordinator_orchestration"),
        global_instruction=MEAL_PLANNER_CONSTITUTION,
        instruction=(
            "ROLE: COORDINATOR\n"
            "Inspect the user's request. Delegate quick culinary substitution or FAQ queries to "
            "`quick_faq_triage_agent`, and delegate meal planning, allergen-safe menu creation, "
            "or grocery basket/checkout requests to `meal_planning_pipeline`."
        ),
        sub_agents=[quick_faq_triage_agent, meal_planning_pipeline],
        before_model_callback=safety_input_guardrail_callback,
        after_model_callback=self_eval_output_guardrail_callback,
    )
    return coordinator


def build_meal_planner_app(router: ModelRouter | None = None) -> App:
    """Build the resumable ADK ``App`` configured with event compaction and multi-agent tree."""
    return App(
        name="meal_planner_concierge",
        root_agent=build_multi_agent_concierge(router=router),
        events_compaction_config=build_events_compaction_config(
            compaction_interval=4,
            overlap_size=1,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


async def run_concierge_turn(
    *,
    user_id: str,
    session_id: str,
    user_message: str,
    session_service: BaseSessionService | None = None,
    consolidator: BackgroundMemoryConsolidator | None = None,
    initial_state: dict[str, Any] | None = None,
    router: ModelRouter | None = None,
) -> dict[str, Any]:
    """Execute one full multi-agent ADK concierge turn with persistent sessions & async memory consolidation.

    Args:
        user_id: Synthetic user ID.
        session_id: Persistent ADK session identifier.
        user_message: Raw user prompt text.
        session_service: Optional persistent ``DatabaseSessionService`` (created automatically if omitted).
        consolidator: Optional ``BackgroundMemoryConsolidator`` scheduling async preference extraction.
        initial_state: Optional initial session state dictionary (e.g., ``declared_allergens``).
        router: Optional ``ModelRouter`` configuration.

    Returns:
        Dictionary containing ``final_response``, ``author_trail``, ``hitl_paused``, and ``session_id``.
    """
    active_session_service = session_service or create_persistent_session_service(
        Path("meal_planner_sessions.db")
    )
    active_consolidator = consolidator or BackgroundMemoryConsolidator(
        PersistentPreferenceStore(Path("meal_planner_memory.db"))
    )
    app = build_meal_planner_app(router=router)
    runner = Runner(
        app=app,
        session_service=active_session_service,
    )

    existing = await active_session_service.get_session(
        app_name=app.name,
        user_id=user_id,
        session_id=session_id,
    )
    if existing is None:
        existing = await active_session_service.create_session(
            app_name=app.name,
            user_id=user_id,
            session_id=session_id,
            state=dict(initial_state or {}),
        )

    with audited_execution(
        actor="concierge_runner",
        action_name="execute_concierge_turn",
        planned_inputs={
            "user_id": user_id,
            "session_id": session_id,
            "user_message": redact_pii(user_message),
        },
    ) as audit:
        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
        author_trail: list[str] = []
        text_outputs: list[str] = []
        hitl_paused = False

        async for event in runner.run_async(
            user_id=user_id,
            session_id=existing.id,
            new_message=content,
        ):
            if event.author:
                author_trail.append(event.author)
            if event.actions and event.actions.requested_tool_confirmations:
                hitl_paused = True
                for conf in event.actions.requested_tool_confirmations.values():
                    hint_text = getattr(conf, "hint", None) or str(conf)
                    text_outputs.append(f"PAUSED_FOR_HUMAN_CONFIRMATION: {hint_text}")
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        text_outputs.append(part.text)
                        if "PAUSED_FOR_HUMAN_CONFIRMATION" in part.text:
                            hitl_paused = True

        final_text = text_outputs[-1] if text_outputs else ""

        # Criterion 8: Fire-and-forget async background memory consolidation task
        updated_session = await active_session_service.get_session(
            app_name=app.name,
            user_id=user_id,
            session_id=existing.id,
        )
        active_consolidator.schedule_consolidation(
            user_id=user_id,
            transcript_messages=[user_message, final_text],
            existing_state=dict(updated_session.state) if updated_session else {},
        )

        outcome = {
            "session_id": existing.id,
            "final_response": final_text,
            "all_responses": text_outputs,
            "author_trail": author_trail,
            "hitl_paused": hitl_paused,
        }
        audit["status"] = "PAUSED_HITL" if hitl_paused else "SUCCESS"
        audit["result"] = {
            "session_id": existing.id,
            "author_trail": author_trail,
            "hitl_paused": hitl_paused,
        }
        return outcome


# Standard ADK root exports (`adk web` / `adk run` compatible)
root_agent = build_multi_agent_concierge()
app = build_meal_planner_app()
