# Synthetic Google ADK Meal Planner Concierge Agent

A strictly synthetic, production-grade **Google Agent Development Kit (ADK)** multi-agent Meal Planner Concierge implemented directly in the repository root with **zero real API keys, zero real customer data, zero external/internal URLs, and zero `print()` statements**.

---

## Architecture Overview

```text
meal_planner_coordinator (ADK LlmAgent — routed to Gemini 2.5 Pro)
├── quick_faq_triage_agent (ADK LlmAgent — routed to Gemini 2.5 Flash)
└── meal_planning_pipeline (ADK SequentialAgent)
    ├── 1. dietary_profiler_agent (ADK LlmAgent, Gemini 2.5 Flash)
    │      └── Tool: calculate_nutrition_targets
    ├── 2. culinary_architect_agent (ADK LlmAgent, Gemini 2.5 Pro)
    │      ├── Tool: search_recipes_catalog
    │      └── Tool: validate_allergen_compliance
    └── 3. grocery_fulfillment_agent (ADK LlmAgent, Gemini 2.5 Flash)
           ├── Tool: estimate_grocery_basket
           └── Tool: submit_grocery_order (Mandatory HITL Confirmation Pause)
```

---

## 19 AgentOps Rubric Criteria Mapping

| # | Category | Criterion | File | Implementing Function / Class |
|---|---|---|---|---|
| 1 | Tool & Interface Design | Specific verb-noun tool names | `tools.py` | `calculate_nutrition_targets`, `search_recipes_catalog`, `validate_allergen_compliance`, `estimate_grocery_basket`, `submit_grocery_order` |
| 2 | Tool & Interface Design | Detailed docstrings for functions & parameters | `tools.py`, `schemas.py` | Google-style docstrings (`Args` / `Returns`) on all 5 tool functions in `tools.py` + `Field(description=...)` on every schema attribute in `schemas.py` |
| 3 | Tool & Interface Design | Pydantic `BaseModel` input/output schemas | `schemas.py`, `tools.py` | `NutritionTargetsInput`/`Output`, `RecipeSearchInput`/`Output`, `AllergenValidationInput`/`Output`, `GroceryBasketInput`/`Output`, `GroceryOrderInput`/`Output` (`TOOL_IO_SCHEMA_REGISTRY`) |
| 4 | Tool & Interface Design | `try/except` error handling returning descriptive recovery instructions to the LLM | `tools.py` | `try ... except (ValidationError, ValueError, KeyError)` blocks inside all 5 tools returning `ToolStatusEnvelope.recovery_instructions` |
| 5 | Context & Memory | Clear "constitution" system prompt | `agent.py` | `MEAL_PLANNER_CONSTITUTION` (injected as `global_instruction` & per-agent `instruction`) |
| 6 | Context & Memory | History compaction / sliding window / summarization | `memory.py` | `MealPlannerEventSummarizer(BaseEventsSummarizer)`, `build_events_compaction_config`, `compact_conversation_history`, `sliding_window_compaction_callback` |
| 7 | Context & Memory | Persistent session database storage | `memory.py` | `create_persistent_session_service` (`DatabaseSessionService` with `sqlite+aiosqlite`) & `PersistentPreferenceStore` (SQLite) |
| 8 | Context & Memory | Async background memory consolidation tasks | `memory.py`, `agent.py` | `BackgroundMemoryConsolidator.schedule_consolidation` (`asyncio.create_task` invoked in `run_concierge_turn`) |
| 9 | Orchestration & Logic | Multi-agent Coordinator/Sequential ADK pattern (not monolithic) | `agent.py` | `build_multi_agent_concierge` (`meal_planner_coordinator` `LlmAgent` + `meal_planning_pipeline` `SequentialAgent` + 4 specialist `LlmAgent` sub-agents) |
| 10 | Orchestration & Logic | Strategic model routing (Gemini Flash for quick tasks, Gemini Pro for planning) | `agent.py` | `ModelRouter.select_model_id` & `ModelRouter.resolve_adk_model` (`gemini-2.5-flash` vs `gemini-2.5-pro`) |
| 11 | Orchestration & Logic | Safety / self-eval guardrail callbacks | `guardrails.py` | `safety_input_guardrail_callback` (`before_model_callback`), `self_eval_output_guardrail_callback` (`after_model_callback`), `before_tool_guardrail_callback` |
| 12 | Orchestration & Logic | Human-in-the-Loop confirmation pause before high-stakes actions | `tools.py` | `submit_grocery_order` (`tool_context.request_confirmation(...)` + `status="pending_confirmation"` gate when `human_confirmed=False`) |
| 13 | Observability & Tracing | Structured JSON logging (no `print` statements) | `observability.py` | `JsonStructuredFormatter`, `get_structured_logger` (verified across entire repo by AST test `test_criterion_13_no_print_statements_anywhere_in_repo`) |
| 14 | Observability & Tracing | Explicit logging of intended action before execution vs. actual outcome after | `observability.py`, `guardrails.py` | `log_intended_action`, `log_actual_outcome`, `audited_execution`, `before_tool_guardrail_callback`, `after_tool_audit_callback` |
| 15 | Observability & Tracing | OpenTelemetry distributed tracing spans | `observability.py` | `configure_tracing`, `traced_span`, `get_recorded_spans` (`TracerProvider` + `InMemorySpanExporter`) |
| 16 | Observability & Tracing | PII redaction scrubbing emails/phone numbers before saving logs or memory | `observability.py`, `memory.py` | `redact_pii` applied inside `JsonStructuredFormatter.format`, `safety_input_guardrail_callback`, `PersistentPreferenceStore.upsert_memory`, and `BackgroundMemoryConsolidator` |
| 17 | Infrastructure & CI/CD | `pytest` automated evaluation suite with a golden dataset | `tests/golden_dataset.json`, `tests/test_golden_eval.py`, `tests/test_agentops_rubric.py` | `test_golden_dataset_end_to_end_evaluation` (6 golden scenarios) + unit/integration rubric suite |
| 18 | Infrastructure & CI/CD | Terraform `.tf` IaC files in `terraform/` | `terraform/versions.tf`, `terraform/variables.tf`, `terraform/main.tf`, `terraform/outputs.tf` | GCS state backend, `google_cloud_run_v2_service.meal_planner_concierge`, `google_service_account.meal_planner_agent_sa`, `google_secret_manager_secret`, least-privilege IAM |
| 19 | Infrastructure & CI/CD | Google Cloud Secret Manager integration for secret loading (no hardcoded keys) | `secrets_manager.py` | `SecretManagerLoader.get_secret` & `load_secret_from_gcp` (`google.cloud.secretmanager.SecretManagerServiceClient`) |

---

## Repository Layout (Root-Level)

```text
.
├── __init__.py                 # ADK package exports (root_agent, app)
├── agent.py                    # Constitution, ModelRouter, Coordinator + SequentialAgent, Runner helper
├── guardrails.py               # Input safety, output allergen self-eval, and tool audit callbacks
├── memory.py                   # SQLite DatabaseSessionService, compaction summarizer, async consolidator
├── observability.py            # JSON logging, before/after action audit, OTel spans, PII redaction
├── schemas.py                  # Pydantic v2 BaseModel input/output schemas
├── secrets_manager.py          # Google Cloud Secret Manager loader (zero hardcoded keys)
├── synthetic_llm.py            # Deterministic offline ADK BaseLlm for API-key-free execution
├── tools.py                    # 5 verb-noun tools with recovery guidance & HITL order pause
├── requirements.txt            # Python runtime and test dependencies
├── pyproject.toml              # Pytest configuration
├── terraform/                  # Google Cloud Terraform IaC (Cloud Run v2, Secret Manager, IAM, GCS state)
│   ├── main.tf
│   ├── outputs.tf
│   ├── variables.tf
│   └── versions.tf
└── tests/                      # Automated pytest rubric & golden dataset evaluation suite
    ├── golden_dataset.json
    ├── test_agentops_rubric.py
    └── test_golden_eval.py
```

---

## Quickstart & Verification

Install dependencies in the active virtual environment and run the full `pytest` verification suite:

```bash
pip install -r requirements.txt
pytest -v
```
