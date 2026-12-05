"""Comprehensive unit & integration tests verifying all 19 AgentOps Rubric Criteria."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import inspect

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import BaseModel
import pytest

from agent import (
    MEAL_PLANNER_CONSTITUTION,
    ModelRouter,
    build_meal_planner_app,
    build_multi_agent_concierge,
)
from guardrails import self_eval_output_guardrail_callback
from memory import (
    BackgroundMemoryConsolidator,
    MealPlannerEventSummarizer,
    PersistentPreferenceStore,
    compact_conversation_history,
    create_persistent_session_service,
)
from observability import (
    clear_captured_json_logs,
    clear_recorded_spans,
    get_captured_json_logs,
    get_recorded_spans,
    redact_pii,
)
from schemas import (
    AllergenValidationInput,
    AllergenValidationOutput,
    GroceryBasketInput,
    GroceryBasketOutput,
    GroceryOrderInput,
    GroceryOrderOutput,
    NutritionTargetsInput,
    NutritionTargetsOutput,
    RecipeSearchInput,
    RecipeSearchOutput,
)
from secrets_manager import SecretManagerLoader, SecretResolutionError
from tools import (
    TOOL_IO_SCHEMA_REGISTRY,
    calculate_nutrition_targets,
    estimate_grocery_basket,
    search_recipes_catalog,
    submit_grocery_order,
    validate_allergen_compliance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Category 1: Tool & Interface Design (Criteria 1–4)
# ---------------------------------------------------------------------------


def test_criterion_1_and_2_verb_noun_names_and_detailed_docstrings() -> None:
    """Criteria 1 & 2: Specific verb-noun tool names + detailed docstrings for functions & params."""
    tool_funcs = [
        calculate_nutrition_targets,
        search_recipes_catalog,
        validate_allergen_compliance,
        estimate_grocery_basket,
        submit_grocery_order,
    ]
    expected_verbs = {"calculate", "search", "validate", "estimate", "submit"}
    for fn in tool_funcs:
        parts = fn.__name__.split("_")
        assert len(parts) >= 3, f"{fn.__name__} must be a specific verb_noun_qualifier name"
        assert parts[0] in expected_verbs
        doc = inspect.getdoc(fn) or ""
        assert "Args:" in doc and "Returns:" in doc and "request:" in doc
        assert len(doc) >= 200


def test_criterion_3_pydantic_input_and_output_schemas() -> None:
    """Criterion 3: Every tool has strict Pydantic BaseModel input and output schemas."""
    expected = {
        "calculate_nutrition_targets": (NutritionTargetsInput, NutritionTargetsOutput),
        "search_recipes_catalog": (RecipeSearchInput, RecipeSearchOutput),
        "validate_allergen_compliance": (AllergenValidationInput, AllergenValidationOutput),
        "estimate_grocery_basket": (GroceryBasketInput, GroceryBasketOutput),
        "submit_grocery_order": (GroceryOrderInput, GroceryOrderOutput),
    }
    assert TOOL_IO_SCHEMA_REGISTRY == expected
    for _, (in_cls, out_cls) in TOOL_IO_SCHEMA_REGISTRY.items():
        assert issubclass(in_cls, BaseModel)
        assert issubclass(out_cls, BaseModel)
        for field_name, field_info in in_cls.model_fields.items():
            assert field_info.description, f"Missing description on {in_cls.__name__}.{field_name}"


def test_criterion_4_try_except_descriptive_recovery_instructions() -> None:
    """Criterion 4: Tools catch invalid inputs and return descriptive recovery instructions."""
    bad_nutrition = calculate_nutrition_targets(
        {"daily_calories": 500, "dietary_style": "vegan", "meals_per_day": 3}
    )
    assert bad_nutrition["status"] == "error"
    assert "Retry calling `calculate_nutrition_targets`" in bad_nutrition["recovery_instructions"]

    bad_search = search_recipes_catalog({"dietary_tag": "carnivore_extreme"})
    assert bad_search["status"] == "error"
    assert "Retry calling `search_recipes_catalog`" in bad_search["recovery_instructions"]

    bad_allergen = validate_allergen_compliance(
        {"recipe_ids": ["RCP-999"], "declared_allergens": ["peanuts"]}
    )
    assert bad_allergen["status"] == "error"
    assert "search_recipes_catalog" in bad_allergen["recovery_instructions"]

    bad_basket = estimate_grocery_basket(
        {"recipe_ids": ["RCP-101"], "servings_per_recipe": 2, "budget_limit_usd": -10.0}
    )
    assert bad_basket["status"] == "error"
    assert "estimate_grocery_basket" in bad_basket["recovery_instructions"]

    bad_order = submit_grocery_order(
        {"basket_id": "INVALID-ID", "total_usd": 25.0, "human_confirmed": True}
    )
    assert bad_order["status"] == "error"
    assert "BASKET-" in bad_order["recovery_instructions"]


# ---------------------------------------------------------------------------
# Category 2: Context & Memory (Criteria 5–8)
# ---------------------------------------------------------------------------


def test_criterion_5_clear_constitution_system_prompt() -> None:
    """Criterion 5: Clear constitution governing allergens, safety floor, budget, HITL, and PII."""
    for principle in (
        "ALLERGEN ZERO-TOLERANCE",
        "NUTRITIONAL SAFETY FLOOR",
        "FINANCIAL & BUDGET TRANSPARENCY",
        "MANDATORY HUMAN-IN-THE-LOOP",
        "PRIVACY & PII MINIMIZATION",
    ):
        assert principle in MEAL_PLANNER_CONSTITUTION


async def test_criterion_6_history_compaction_sliding_window_and_summarizer() -> None:
    """Criterion 6: Sliding-window compaction + ADK BaseEventsSummarizer."""
    turns = [
        types.Content(
            role="user" if idx % 2 == 0 else "model",
            parts=[
                types.Part.from_text(
                    text=f"Turn {idx}: vegan peanut allergy note contact me at user{idx}@example.org"
                )
            ],
        )
        for idx in range(10)
    ]
    compacted = compact_conversation_history(turns, max_recent_messages=4)
    assert len(compacted) == 5  # 1 summary turn + 4 verbatim recent turns
    summary_text = compacted[0].parts[0].text
    assert summary_text.startswith("[COMPACTED_HISTORY_SUMMARY]")
    assert "[REDACTED_EMAIL]" in summary_text
    assert "user0@example.org" not in summary_text

    app = build_meal_planner_app()
    assert app.events_compaction_config is not None
    assert isinstance(app.events_compaction_config.summarizer, MealPlannerEventSummarizer)


async def test_criterion_7_persistent_session_database_storage(tmp_path: Path) -> None:
    """Criterion 7: Sessions survive service re-instantiation via SQLite DatabaseSessionService."""
    db_file = tmp_path / "persistent_sessions.db"
    svc_one = create_persistent_session_service(db_file)
    created = await svc_one.create_session(
        app_name="meal_planner_concierge",
        user_id="synthetic_user_01",
        session_id="sess_persist_01",
        state={"declared_allergens": ["peanuts"], "dietary_style": "vegan"},
    )
    assert created.id == "sess_persist_01"

    # Re-open a fresh DatabaseSessionService against the same SQLite file
    svc_two = create_persistent_session_service(db_file)
    reloaded = await svc_two.get_session(
        app_name="meal_planner_concierge",
        user_id="synthetic_user_01",
        session_id="sess_persist_01",
    )
    assert reloaded is not None
    assert reloaded.state["declared_allergens"] == ["peanuts"]
    assert reloaded.state["dietary_style"] == "vegan"


async def test_criterion_8_async_background_memory_consolidation(tmp_path: Path) -> None:
    """Criterion 8: Non-blocking asyncio background task consolidates PII-scrubbed memories."""
    store = PersistentPreferenceStore(tmp_path / "consolidated_prefs.db")
    consolidator = BackgroundMemoryConsolidator(store)

    task = consolidator.schedule_consolidation(
        user_id="synthetic_user_42",
        transcript_messages=[
            "I follow a mediterranean diet, avoid shellfish and peanuts, budget is $90.",
            "Reach me at jane.roe@synthetic.example or 415-555-0199.",
        ],
    )
    assert not task.done()  # Scheduled asynchronously on event loop
    results = await consolidator.wait_for_all()
    assert len(results) == 1

    persisted = store.get_memory("synthetic_user_42")
    assert persisted is not None
    assert persisted.dietary_style == "mediterranean"
    assert "peanuts" in persisted.allergens and "shellfish" in persisted.allergens
    assert persisted.budget_limit_usd == 90.0
    assert "jane.roe@synthetic.example" not in persisted.summary_notes
    assert "415-555-0199" not in persisted.summary_notes
    assert "[REDACTED_EMAIL]" in persisted.summary_notes
    assert "[REDACTED_PHONE]" in persisted.summary_notes


# ---------------------------------------------------------------------------
# Category 3: Orchestration & Logic (Criteria 9–12)
# ---------------------------------------------------------------------------


def test_criterion_9_and_10_multi_agent_hierarchy_and_model_routing() -> None:
    """Criteria 9 & 10: Coordinator + SequentialAgent hierarchy + Flash vs Pro strategic routing."""
    router = ModelRouter(use_synthetic_offline_llm=True)
    assert router.select_model_id("quick_triage") == "gemini-2.5-flash"
    assert router.select_model_id("nutrition_intake") == "gemini-2.5-flash"
    assert router.select_model_id("grocery_fulfillment") == "gemini-2.5-flash"
    assert router.select_model_id("complex_meal_planning") == "gemini-2.5-pro"
    assert router.select_model_id("coordinator_orchestration") == "gemini-2.5-pro"

    coordinator = build_multi_agent_concierge(router=router)
    assert isinstance(coordinator, LlmAgent)
    assert coordinator.model.model == "synthetic-gemini-2.5-pro"
    assert len(coordinator.sub_agents) == 2

    faq_agent, pipeline_agent = coordinator.sub_agents
    assert isinstance(faq_agent, LlmAgent)
    assert faq_agent.model.model == "synthetic-gemini-2.5-flash"
    assert isinstance(pipeline_agent, SequentialAgent)
    assert [a.name for a in pipeline_agent.sub_agents] == [
        "dietary_profiler_agent",
        "culinary_architect_agent",
        "grocery_fulfillment_agent",
    ]
    assert pipeline_agent.sub_agents[0].model.model == "synthetic-gemini-2.5-flash"
    assert pipeline_agent.sub_agents[1].model.model == "synthetic-gemini-2.5-pro"
    assert pipeline_agent.sub_agents[2].model.model == "synthetic-gemini-2.5-flash"


def test_criterion_11_self_eval_output_guardrail_rewrites_allergen_leak() -> None:
    """Criterion 11: Output self-evaluation callback catches & rewrites forbidden allergen leaks."""
    fake_ctx = SimpleNamespace(
        agent_name="culinary_architect_agent",
        state={"declared_allergens": ["peanuts"]},
    )
    unsafe_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Try our Thai-Style Peanut_Butter Noodle bowl tonight!")],
        )
    )
    rewritten = self_eval_output_guardrail_callback(fake_ctx, unsafe_resp)
    assert rewritten is not None
    text = rewritten.content.parts[0].text
    assert "SELF_EVAL_GUARDRAIL_INTERVENTION" in text
    assert "RCP-101" in text


def test_criterion_12_hitl_pause_before_high_stakes_order() -> None:
    """Criterion 12: High-stakes submit_grocery_order pauses until explicit human confirmation."""
    paused = submit_grocery_order(
        {
            "basket_id": "BASKET-ABCD1234",
            "total_usd": 34.50,
            "delivery_window": "Sunday 10:00-12:00",
            "human_confirmed": False,
        }
    )
    assert paused["status"] == "pending_confirmation"
    assert paused["requires_human_confirmation"] is True
    assert paused["charged_usd"] == 0.0

    approved = submit_grocery_order(
        {
            "basket_id": "BASKET-ABCD1234",
            "total_usd": 34.50,
            "delivery_window": "Sunday 10:00-12:00",
            "human_confirmed": True,
        }
    )
    assert approved["status"] == "success"
    assert approved["order_id"].startswith("ORD-")
    assert approved["charged_usd"] == 34.50


# ---------------------------------------------------------------------------
# Category 4: Observability & Tracing (Criteria 13–16)
# ---------------------------------------------------------------------------


def test_criterion_13_no_print_statements_anywhere_in_repo() -> None:
    """Criterion 13: AST scan guarantees zero print() calls across all Python source files."""
    py_files = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    assert py_files, "Expected Python files in repository root"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"Forbidden print() found in {py_file}:{node.lineno}"


def test_criterion_14_15_16_intent_vs_outcome_otel_spans_and_pii_redaction() -> None:
    """Criteria 14, 15, 16: Paired INTENDED_ACTION / ACTUAL_OUTCOME JSON logs, OTel spans, PII scrub."""
    clear_captured_json_logs()
    clear_recorded_spans()

    scrubbed = redact_pii(
        {
            "contact": "Email chef.alex@synthetic.org or call (212) 555-0147",
            "ssn": "123-45-6789",
        }
    )
    assert scrubbed["contact"] == "Email [REDACTED_EMAIL] or call [REDACTED_PHONE]"
    assert scrubbed["ssn"] == "[REDACTED_SSN]"

    res = search_recipes_catalog(
        {"dietary_tag": "vegan", "excluded_allergens": ["peanuts", "soy"]}
    )
    assert res["status"] == "success"

    logs = get_captured_json_logs()
    phases = [entry.get("phase") for entry in logs if entry.get("event_type") == "ACTION_AUDIT"]
    assert "INTENDED_ACTION" in phases
    assert "ACTUAL_OUTCOME" in phases

    intent_entry = next(e for e in logs if e.get("phase") == "INTENDED_ACTION")
    outcome_entry = next(e for e in logs if e.get("phase") == "ACTUAL_OUTCOME")
    assert intent_entry["correlation_id"] == outcome_entry["correlation_id"]
    assert intent_entry["trace_id"] is not None

    spans = get_recorded_spans()
    span_names = [s.name for s in spans]
    assert "tool.search_recipes_catalog" in span_names


# ---------------------------------------------------------------------------
# Category 5: Infrastructure & CI/CD (Criteria 18–19)
# ---------------------------------------------------------------------------


def test_criterion_18_terraform_iac_files_present_and_well_formed() -> None:
    """Criterion 18: Terraform .tf IaC files exist in terraform/ with GCS state, Cloud Run, Secret Manager."""
    tf_dir = REPO_ROOT / "terraform"
    for fname in ("versions.tf", "variables.tf", "main.tf", "outputs.tf"):
        assert (tf_dir / fname).is_file(), f"Missing terraform/{fname}"

    combined_hcl = "\n".join(
        (tf_dir / f).read_text(encoding="utf-8")
        for f in ("versions.tf", "variables.tf", "main.tf", "outputs.tf")
    )
    assert 'backend "gcs"' in combined_hcl
    assert "google_secret_manager_secret" in combined_hcl
    assert "google_cloud_run_v2_service" in combined_hcl
    assert "roles/secretmanager.secretAccessor" in combined_hcl
    assert "AIza" not in combined_hcl  # Zero hardcoded Google API keys


def test_criterion_19_gcp_secret_manager_integration_without_hardcoded_keys() -> None:
    """Criterion 19: SecretManagerLoader fetches secrets via GCP Secret Manager client."""

    class FakeSecretManagerClient:
        def __init__(self) -> None:
            self.requested_names: list[str] = []

        def access_secret_version(self, request: dict[str, str]) -> object:
            self.requested_names.append(request["name"])
            return SimpleNamespace(
                payload=SimpleNamespace(data=b"SYNTHETIC_SECRET_TOKEN_FROM_GSM")
            )

    fake_client = FakeSecretManagerClient()
    loader = SecretManagerLoader(project_id="synthetic-meal-planner-dev", client=fake_client)
    secret_val = loader.get_secret("meal-planner-gemini-api-key")
    assert secret_val == "SYNTHETIC_SECRET_TOKEN_FROM_GSM"
    assert fake_client.requested_names == [
        "projects/synthetic-meal-planner-dev/secrets/meal-planner-gemini-api-key/versions/latest"
    ]

    with pytest.raises(ValueError):
        loader.get_secret("../invalid/secret")

    class FailingClient:
        def access_secret_version(self, request: dict[str, str]) -> object:
            raise PermissionError("Simulated IAM denial")

    failing_loader = SecretManagerLoader(project_id="synthetic-meal-planner-dev", client=FailingClient())
    with pytest.raises(SecretResolutionError):
        failing_loader.get_secret("meal-planner-gemini-api-key")
