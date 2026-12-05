"""Deterministic synthetic ADK BaseLlm enabling offline multi-agent execution with zero API keys.

Supports full Google ADK Coordinator transfers, SequentialAgent pipelines, FunctionTool invocations,
Human-in-the-Loop confirmation pauses/resumptions, and strategic model routing inspection
(`gemini-2.5-flash` vs `gemini-2.5-pro`).
"""

from __future__ import annotations

import re
from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from observability import traced_span


def _collect_all_user_text(llm_request: LlmRequest) -> str:
    chunks: list[str] = []
    for content in llm_request.contents or []:
        if content.role == "user" and content.parts:
            for part in content.parts:
                if part.text:
                    chunks.append(part.text)
    return " ".join(chunks)


def _find_function_responses(llm_request: LlmRequest) -> dict[str, dict[str, object]]:
    responses: dict[str, dict[str, object]] = {}
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if part.function_response and part.function_response.name:
                resp = part.function_response.response
                if isinstance(resp, dict):
                    responses[part.function_response.name] = resp
    return responses


def _available_tool_names(llm_request: LlmRequest) -> set[str]:
    names: set[str] = set()
    if llm_request.config and llm_request.config.tools:
        for tool in llm_request.config.tools:
            if hasattr(tool, "function_declarations") and tool.function_declarations:
                for decl in tool.function_declarations:
                    if decl.name:
                        names.add(decl.name)
    return names


def _parse_preferences(text: str) -> tuple[str, list[str], int, float, bool, bool]:
    lowered = text.lower()
    diet = "omnivore"
    for candidate in ("vegan", "vegetarian", "mediterranean", "high_protein"):
        if candidate.replace("_", " ") in lowered or candidate in lowered:
            diet = candidate
            break

    allergens: list[str] = []
    for allergen, kws in {
        "peanuts": ("peanut", "peanuts"),
        "shellfish": ("shellfish", "shrimp"),
        "gluten": ("gluten", "celiac"),
        "dairy": ("dairy", "lactose"),
        "soy": ("soy",),
    }.items():
        if any(kw in lowered for kw in kws):
            allergens.append(allergen)

    cal_match = re.search(r"\b([1-4]\d{3})\s*(?:kcal|calories)\b", lowered)
    calories = int(cal_match.group(1)) if cal_match else 2000

    budget_match = re.search(r"\$(\d+(?:\.\d{1,2})?)", text)
    budget = float(budget_match.group(1)) if budget_match else 75.0

    wants_order = any(
        phrase in lowered
        for phrase in ("place order", "submit order", "checkout", "buy groceries", "order groceries")
    )
    human_confirmed = any(
        phrase in lowered
        for phrase in ("confirm order", "approved", "yes confirm", "human_confirmed=true")
    )
    return diet, sorted(allergens), calories, budget, wants_order, human_confirmed


class SyntheticMealPlannerLlm(BaseLlm):
    """Offline synthetic ``BaseLlm`` implementing realistic multi-agent ADK tool/transfer turns."""

    model: str

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"synthetic-gemini-.*"]

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Deterministically drive Coordinator routing, Sequential pipeline stages, and tools."""
        sys_inst = ""
        if llm_request.config and llm_request.config.system_instruction:
            sys_inst = str(llm_request.config.system_instruction)

        user_text = _collect_all_user_text(llm_request)
        tool_responses = _find_function_responses(llm_request)
        tool_names = _available_tool_names(llm_request)
        diet, allergens, calories, budget, wants_order, human_confirmed = _parse_preferences(
            user_text
        )

        with traced_span(
            f"llm.generate.{self.model}",
            attributes={
                "gen_ai.system": "google_adk_synthetic",
                "gen_ai.request.model": self.model,
                "agentops.available_tools": sorted(tool_names),
            },
        ):
            # 1. Coordinator agent routing via ADK transfer_to_agent
            if "transfer_to_agent" in tool_names and "ROLE: COORDINATOR" in sys_inst:
                lowered = user_text.lower()
                is_quick_faq = any(
                    kw in lowered
                    for kw in ("substitute", "swap", "quick tip", "how many calories in", "faq")
                ) and not wants_order and "meal plan" not in lowered
                target_agent = (
                    "quick_faq_triage_agent" if is_quick_faq else "meal_planning_pipeline"
                )
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="transfer_to_agent",
                                args={"agent_name": target_agent},
                            )
                        ],
                    )
                )
                return

            # 2. Quick FAQ triage specialist (Gemini Flash)
            if "ROLE: QUICK_FAQ_TRIAGE" in sys_inst:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"[Quick Triage | {self.model}] Culinary substitution tip: "
                                    "For dairy-free or vegan cooking, swap heavy cream with unsweetened "
                                    "coconut milk or blended silken tofu (omit soy if soy-allergic), "
                                    "and use nutritional yeast in place of grated parmesan."
                                )
                            )
                        ],
                    )
                )
                return

            # 3. Stage 1 of SequentialAgent: Dietary Profiler (Gemini Flash)
            if "ROLE: DIETARY_PROFILER" in sys_inst:
                if "calculate_nutrition_targets" not in tool_responses:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="calculate_nutrition_targets",
                                    args={
                                        "request": {
                                            "daily_calories": calories,
                                            "dietary_style": diet,
                                            "meals_per_day": 3,
                                        }
                                    },
                                )
                            ],
                        )
                    )
                    return

                targets = tool_responses["calculate_nutrition_targets"]
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"Dietary profile computed ({diet}, excluded allergens={allergens or ['none']}): "
                                    f"{targets.get('daily_calories')} kcal/day "
                                    f"({targets.get('protein_grams')}g protein, "
                                    f"{targets.get('carbs_grams')}g carbs, "
                                    f"{targets.get('fat_grams')}g fat)."
                                )
                            )
                        ],
                    )
                )
                return

            # 4. Stage 2 of SequentialAgent: Culinary Architect (Gemini Pro)
            if "ROLE: CULINARY_ARCHITECT" in sys_inst:
                if "search_recipes_catalog" not in tool_responses:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="search_recipes_catalog",
                                    args={
                                        "request": {
                                            "dietary_tag": diet,
                                            "excluded_allergens": allergens,
                                            "max_calories_per_serving": 750,
                                            "max_prep_minutes": 45,
                                        }
                                    },
                                )
                            ],
                        )
                    )
                    return

                matched = tool_responses["search_recipes_catalog"].get("matched_recipes", [])
                chosen_ids = [
                    r["recipe_id"] for r in matched[:2] if isinstance(r, dict) and "recipe_id" in r
                ] or ["RCP-101"]

                if "validate_allergen_compliance" not in tool_responses:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="validate_allergen_compliance",
                                    args={
                                        "request": {
                                            "recipe_ids": chosen_ids,
                                            "declared_allergens": allergens,
                                        }
                                    },
                                )
                            ],
                        )
                    )
                    return

                titles = [
                    f"{r['recipe_id']}: {r['title']}"
                    for r in matched[:2]
                    if isinstance(r, dict)
                ]
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"Curated allergen-verified {diet} meal plan ({', '.join(titles)}) "
                                    f"with excluded allergens={allergens or ['none']}."
                                )
                            )
                        ],
                    )
                )
                return

            # 5. Stage 3 of SequentialAgent: Grocery Fulfillment (Gemini Flash + HITL)
            if "ROLE: GROCERY_FULFILLMENT" in sys_inst:
                # Pick safe recipe IDs based on dietary & allergen filters
                safe_ids = ["RCP-101", "RCP-103"]
                if diet in ("mediterranean", "high_protein") and "vegan" not in diet:
                    safe_ids = ["RCP-101", "RCP-104"]

                if "estimate_grocery_basket" not in tool_responses:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="estimate_grocery_basket",
                                    args={
                                        "request": {
                                            "recipe_ids": safe_ids,
                                            "servings_per_recipe": 2,
                                            "budget_limit_usd": budget,
                                        }
                                    },
                                )
                            ],
                        )
                    )
                    return

                basket = tool_responses["estimate_grocery_basket"]
                basket_id = str(basket.get("basket_id", "BASKET-DEFAULT1"))
                est_total = float(basket.get("estimated_total_usd", 16.60))

                if wants_order and "submit_grocery_order" not in tool_responses:
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="submit_grocery_order",
                                    args={
                                        "request": {
                                            "basket_id": basket_id,
                                            "total_usd": est_total,
                                            "delivery_window": "Saturday 09:00-11:00",
                                            "human_confirmed": human_confirmed,
                                        }
                                    },
                                )
                            ],
                        )
                    )
                    return

                if "submit_grocery_order" in tool_responses:
                    order_res = tool_responses["submit_grocery_order"]
                    if order_res.get("status") == "pending_confirmation":
                        yield LlmResponse(
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part.from_text(
                                        text=(
                                            f"PAUSED_FOR_HUMAN_CONFIRMATION: Basket {basket_id} "
                                            f"(${est_total:.2f} USD, within ${budget:.2f} budget) is ready. "
                                            f"{order_res.get('confirmation_prompt')} "
                                            "Reply with confirmation to finalize your order."
                                        )
                                    )
                                ],
                            )
                        )
                        return

                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        f"ORDER_CONFIRMED: Grocery order {order_res.get('order_id')} "
                                        f"submitted for basket {basket_id} (${est_total:.2f} USD). "
                                        f"Allergens excluded: {allergens or ['none']}."
                                    )
                                )
                            ],
                        )
                    )
                    return

                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"Meal Plan & Grocery Summary: Selected recipes {', '.join(safe_ids)} "
                                    f"for {diet} diet ({calories} kcal/day, excluded allergens: "
                                    f"{allergens or ['none']}). Estimated basket {basket_id} total is "
                                    f"${est_total:.2f} USD (budget cap: ${budget:.2f} USD). "
                                    "Ask to place order when you are ready for checkout confirmation."
                                )
                            )
                        ],
                    )
                )
                return

            # Fallback response (e.g. summarization calls)
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="Conversation Language: English\nSummary: Synthetic concierge summary."
                        )
                    ],
                )
            )
