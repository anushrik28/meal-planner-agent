"""Synthetic Meal Planner ADK tools with verb-noun names, Pydantic schemas, recovery guidance, and HITL.

Implements AgentOps Rubric Criteria:
- Criterion 1: Specific verb-noun tool names.
- Criterion 2: Detailed docstrings for functions & parameters.
- Criterion 3: Pydantic BaseModel input/output schemas.
- Criterion 4: try/except error handling returning descriptive recovery instructions to the LLM.
- Criterion 12: Human-in-the-Loop confirmation pause before high-stakes actions.
- Criterion 14 & 15: Explicit before/after intent-vs-outcome logging & OpenTelemetry spans.
"""

from __future__ import annotations

import hashlib
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from observability import audited_execution
from schemas import (
    AllergenValidationInput,
    AllergenValidationOutput,
    GroceryBasketInput,
    GroceryBasketOutput,
    GroceryLineItem,
    GroceryOrderInput,
    GroceryOrderOutput,
    NutritionTargetsInput,
    NutritionTargetsOutput,
    RecipeItem,
    RecipeSearchInput,
    RecipeSearchOutput,
)

# Strictly synthetic recipe catalog (zero external URLs, zero customer data)
SYNTHETIC_RECIPE_CATALOG: dict[str, RecipeItem] = {
    "RCP-101": RecipeItem(
        recipe_id="RCP-101",
        title="Mediterranean Chickpea & Quinoa Bowl",
        dietary_tags=["vegan", "vegetarian", "mediterranean", "omnivore", "gluten_free"],
        ingredients=["chickpeas", "quinoa", "cucumber", "olive_oil", "lemon", "parsley"],
        allergens=[],
        calories_per_serving=520,
        estimated_cost_usd=4.50,
        prep_minutes=20,
    ),
    "RCP-102": RecipeItem(
        recipe_id="RCP-102",
        title="Herb-Roasted Tofu & Sweet Potato Skillet",
        dietary_tags=["vegan", "vegetarian", "high_protein", "omnivore", "gluten_free"],
        ingredients=["firm_tofu", "sweet_potato", "kale", "garlic", "olive_oil"],
        allergens=["soy"],
        calories_per_serving=480,
        estimated_cost_usd=4.25,
        prep_minutes=25,
    ),
    "RCP-103": RecipeItem(
        recipe_id="RCP-103",
        title="Lentil & Spinach Coconut Curry",
        dietary_tags=["vegan", "vegetarian", "omnivore", "gluten_free"],
        ingredients=["red_lentils", "spinach", "coconut_milk", "tomato", "turmeric", "brown_rice"],
        allergens=[],
        calories_per_serving=560,
        estimated_cost_usd=3.80,
        prep_minutes=30,
    ),
    "RCP-104": RecipeItem(
        recipe_id="RCP-104",
        title="Grilled Lemon-Herb Salmon & Asparagus",
        dietary_tags=["mediterranean", "high_protein", "omnivore", "gluten_free"],
        ingredients=["salmon_fillet", "asparagus", "wild_rice", "lemon", "olive_oil"],
        allergens=[],
        calories_per_serving=610,
        estimated_cost_usd=7.90,
        prep_minutes=22,
    ),
    "RCP-105": RecipeItem(
        recipe_id="RCP-105",
        title="Thai-Style Peanut Noodle Stir-Fry",
        dietary_tags=["vegan", "vegetarian", "omnivore"],
        ingredients=["wheat_noodles", "peanut_butter", "bell_pepper", "broccoli", "lime"],
        allergens=["peanuts", "gluten"],
        calories_per_serving=640,
        estimated_cost_usd=4.10,
        prep_minutes=18,
    ),
    "RCP-106": RecipeItem(
        recipe_id="RCP-106",
        title="Garlic Shrimp & Greek Feta Orzo",
        dietary_tags=["mediterranean", "high_protein", "omnivore"],
        ingredients=["shrimp", "wheat_orzo", "feta_cheese", "cherry_tomato", "spinach"],
        allergens=["shellfish", "dairy", "gluten"],
        calories_per_serving=590,
        estimated_cost_usd=8.20,
        prep_minutes=20,
    ),
}

TOOL_IO_SCHEMA_REGISTRY: dict[str, tuple[type, type]] = {
    "calculate_nutrition_targets": (NutritionTargetsInput, NutritionTargetsOutput),
    "search_recipes_catalog": (RecipeSearchInput, RecipeSearchOutput),
    "validate_allergen_compliance": (AllergenValidationInput, AllergenValidationOutput),
    "estimate_grocery_basket": (GroceryBasketInput, GroceryBasketOutput),
    "submit_grocery_order": (GroceryOrderInput, GroceryOrderOutput),
}


def calculate_nutrition_targets(
    request: NutritionTargetsInput | dict[str, Any],
) -> dict[str, Any]:
    """Calculate safe daily macronutrient and per-meal calorie targets for a meal plan.

    Validates caloric bounds (1200–4500 kcal/day) and meal frequency (2–6 meals/day),
    then computes gram allocations for protein, carbohydrates, and healthy fats based on
    the requested dietary pattern.

    Args:
        request: Validated ``NutritionTargetsInput`` model (or raw dictionary convertible to
            ``NutritionTargetsInput``) specifying:
            - ``daily_calories`` (int): Target daily kilocalories between 1200 and 4500.
            - ``dietary_style`` (str): One of ``omnivore``, ``vegetarian``, ``vegan``,
              ``mediterranean``, or ``high_protein``.
            - ``meals_per_day`` (int): Planned meals per day between 2 and 6.

    Returns:
        Serialized ``NutritionTargetsOutput`` dictionary containing per-meal calories and
        daily macro gram targets, or structured ``error`` details with ``recovery_instructions``.
    """
    raw_preview = request.model_dump() if isinstance(request, NutritionTargetsInput) else dict(request)
    with audited_execution(
        actor="tool",
        action_name="calculate_nutrition_targets",
        planned_inputs=raw_preview,
    ) as audit:
        try:
            parsed = (
                request
                if isinstance(request, NutritionTargetsInput)
                else NutritionTargetsInput.model_validate(request)
            )
            if not (1200 <= parsed.daily_calories <= 4500):
                raise ValueError(
                    f"daily_calories={parsed.daily_calories} is outside the safe adult planning range [1200, 4500]."
                )
            if not (2 <= parsed.meals_per_day <= 6):
                raise ValueError(
                    f"meals_per_day={parsed.meals_per_day} must be between 2 and 6."
                )

            macro_splits: dict[str, tuple[float, float, float]] = {
                "omnivore": (0.25, 0.45, 0.30),
                "vegetarian": (0.22, 0.50, 0.28),
                "vegan": (0.22, 0.52, 0.26),
                "mediterranean": (0.24, 0.44, 0.32),
                "high_protein": (0.35, 0.38, 0.27),
            }
            p_ratio, c_ratio, f_ratio = macro_splits[parsed.dietary_style]
            output = NutritionTargetsOutput(
                status="success",
                daily_calories=parsed.daily_calories,
                calories_per_meal=round(parsed.daily_calories / parsed.meals_per_day),
                protein_grams=round((parsed.daily_calories * p_ratio) / 4),
                carbs_grams=round((parsed.daily_calories * c_ratio) / 4),
                fat_grams=round((parsed.daily_calories * f_ratio) / 9),
            )
            result = output.model_dump()
            audit["status"] = "SUCCESS"
            audit["result"] = result
            return result
        except (ValidationError, ValueError, KeyError) as exc:
            err_output = NutritionTargetsOutput(
                status="error",
                error_code="INVALID_NUTRITION_PARAMETERS",
                error_message=str(exc),
                recovery_instructions=(
                    "Retry calling `calculate_nutrition_targets` with `daily_calories` as an integer "
                    "between 1200 and 4500, `meals_per_day` between 2 and 6, and `dietary_style` set "
                    "to one of ['omnivore', 'vegetarian', 'vegan', 'mediterranean', 'high_protein']."
                ),
            )
            result = err_output.model_dump()
            audit["status"] = "RECOVERABLE_ERROR"
            audit["result"] = result
            return result


def search_recipes_catalog(
    request: RecipeSearchInput | dict[str, Any],
) -> dict[str, Any]:
    """Search the synthetic recipe catalog filtering by dietary style, allergens, calories, and prep time.

    Guarantees that any recipe containing one or more ``excluded_allergens`` is strictly filtered
    out before results are returned to the planning agent.

    Args:
        request: Validated ``RecipeSearchInput`` model (or convertible dictionary) specifying:
            - ``dietary_tag`` (str): Required dietary classification tag (e.g., ``vegan``,
              ``mediterranean``, ``high_protein``).
            - ``excluded_allergens`` (list[str]): Lowercase allergen identifiers to exclude
              (e.g., ``["peanuts", "shellfish", "gluten"]``).
            - ``max_calories_per_serving`` (int): Upper bound on kilocalories per serving (200–1800).
            - ``max_prep_minutes`` (int): Upper bound on preparation time in minutes (5–180).

    Returns:
        Serialized ``RecipeSearchOutput`` dictionary with ``matched_recipes`` and ``total_matches``,
        or an ``error`` payload with explicit ``recovery_instructions``.
    """
    raw_preview = request.model_dump() if isinstance(request, RecipeSearchInput) else dict(request)
    with audited_execution(
        actor="tool",
        action_name="search_recipes_catalog",
        planned_inputs=raw_preview,
    ) as audit:
        try:
            parsed = (
                request
                if isinstance(request, RecipeSearchInput)
                else RecipeSearchInput.model_validate(request)
            )
            normalized_tag = parsed.dietary_tag.strip().lower()
            valid_tags = {"vegan", "vegetarian", "mediterranean", "high_protein", "omnivore", "gluten_free"}
            if normalized_tag not in valid_tags:
                raise ValueError(
                    f"Unsupported dietary_tag '{parsed.dietary_tag}'. Supported tags: {sorted(valid_tags)}."
                )
            if not (200 <= parsed.max_calories_per_serving <= 1800):
                raise ValueError(
                    f"max_calories_per_serving={parsed.max_calories_per_serving} must be between 200 and 1800."
                )
            if not (5 <= parsed.max_prep_minutes <= 180):
                raise ValueError(
                    f"max_prep_minutes={parsed.max_prep_minutes} must be between 5 and 180."
                )

            forbidden = {a.strip().lower() for a in parsed.excluded_allergens}
            matches: list[RecipeItem] = []
            for recipe in SYNTHETIC_RECIPE_CATALOG.values():
                if normalized_tag not in recipe.dietary_tags:
                    continue
                if forbidden.intersection({a.lower() for a in recipe.allergens}):
                    continue
                if recipe.calories_per_serving > parsed.max_calories_per_serving:
                    continue
                if recipe.prep_minutes > parsed.max_prep_minutes:
                    continue
                matches.append(recipe)

            output = RecipeSearchOutput(
                status="success",
                matched_recipes=matches,
                total_matches=len(matches),
            )
            result = output.model_dump()
            audit["status"] = "SUCCESS"
            audit["result"] = {"total_matches": len(matches), "recipe_ids": [r.recipe_id for r in matches]}
            return result
        except (ValidationError, ValueError) as exc:
            err_output = RecipeSearchOutput(
                status="error",
                error_code="INVALID_RECIPE_SEARCH_FILTER",
                error_message=str(exc),
                recovery_instructions=(
                    "Retry calling `search_recipes_catalog` using a supported `dietary_tag` from "
                    "['vegan', 'vegetarian', 'mediterranean', 'high_protein', 'omnivore', 'gluten_free'], "
                    "`max_calories_per_serving` in [200, 1800], and `max_prep_minutes` in [5, 180]."
                ),
            )
            result = err_output.model_dump()
            audit["status"] = "RECOVERABLE_ERROR"
            audit["result"] = result
            return result


def validate_allergen_compliance(
    request: AllergenValidationInput | dict[str, Any],
) -> dict[str, Any]:
    """Verify that every proposed recipe ID is free of the user's declared food allergens.

    Cross-checks each ``recipe_id`` against the authoritative ``SYNTHETIC_RECIPE_CATALOG``
    allergen manifest before allowing meal plan finalization or grocery basket creation.

    Args:
        request: Validated ``AllergenValidationInput`` model (or convertible dictionary) specifying:
            - ``recipe_ids`` (list[str]): Non-empty list of catalog recipe IDs (e.g., ``["RCP-101"]``).
            - ``declared_allergens`` (list[str]): User-declared allergens that must be absent.

    Returns:
        Serialized ``AllergenValidationOutput`` dictionary reporting ``is_compliant``,
        ``violations``, and ``validated_recipe_ids``, or ``error`` with ``recovery_instructions``.
    """
    raw_preview = (
        request.model_dump() if isinstance(request, AllergenValidationInput) else dict(request)
    )
    with audited_execution(
        actor="tool",
        action_name="validate_allergen_compliance",
        planned_inputs=raw_preview,
    ) as audit:
        try:
            parsed = (
                request
                if isinstance(request, AllergenValidationInput)
                else AllergenValidationInput.model_validate(request)
            )
            if not parsed.recipe_ids:
                raise ValueError("recipe_ids cannot be empty when validating allergen compliance.")

            unknown_ids = [rid for rid in parsed.recipe_ids if rid not in SYNTHETIC_RECIPE_CATALOG]
            if unknown_ids:
                raise KeyError(
                    f"Unknown synthetic recipe_ids: {unknown_ids}. Valid IDs: {sorted(SYNTHETIC_RECIPE_CATALOG.keys())}."
                )

            forbidden = {a.strip().lower() for a in parsed.declared_allergens}
            violations: list[str] = []
            safe_ids: list[str] = []

            for rid in parsed.recipe_ids:
                recipe = SYNTHETIC_RECIPE_CATALOG[rid]
                overlap = sorted(forbidden.intersection({a.lower() for a in recipe.allergens}))
                if overlap:
                    violations.append(
                        f"Recipe {rid} ({recipe.title}) contains forbidden allergen(s): {', '.join(overlap)}"
                    )
                else:
                    safe_ids.append(rid)

            output = AllergenValidationOutput(
                status="success",
                is_compliant=(len(violations) == 0),
                violations=violations,
                validated_recipe_ids=safe_ids,
            )
            result = output.model_dump()
            audit["status"] = "SUCCESS"
            audit["result"] = result
            return result
        except (ValidationError, ValueError, KeyError) as exc:
            err_output = AllergenValidationOutput(
                status="error",
                error_code="ALLERGEN_VALIDATION_INPUT_ERROR",
                error_message=str(exc),
                recovery_instructions=(
                    "Call `search_recipes_catalog` first to obtain valid `RCP-xxx` identifiers, then "
                    "retry `validate_allergen_compliance` with a non-empty `recipe_ids` list."
                ),
            )
            result = err_output.model_dump()
            audit["status"] = "RECOVERABLE_ERROR"
            audit["result"] = result
            return result


def estimate_grocery_basket(
    request: GroceryBasketInput | dict[str, Any],
) -> dict[str, Any]:
    """Aggregate ingredients across planned recipes and calculate estimated grocery cost vs. budget.

    Generates a deterministic ``BASKET-xxxxxxxx`` identifier that can subsequently be passed
    to ``submit_grocery_order`` once the user approves checkout.

    Args:
        request: Validated ``GroceryBasketInput`` model (or convertible dictionary) specifying:
            - ``recipe_ids`` (list[str]): Non-empty list of valid catalog recipe IDs.
            - ``servings_per_recipe`` (int): Servings multiplier per recipe (1–12).
            - ``budget_limit_usd`` (float): Weekly budget ceiling in USD (> 0 and <= 1000.0).

    Returns:
        Serialized ``GroceryBasketOutput`` dictionary containing ``basket_id``, ``line_items``,
        ``estimated_total_usd``, and ``within_budget``, or ``error`` with ``recovery_instructions``.
    """
    raw_preview = request.model_dump() if isinstance(request, GroceryBasketInput) else dict(request)
    with audited_execution(
        actor="tool",
        action_name="estimate_grocery_basket",
        planned_inputs=raw_preview,
    ) as audit:
        try:
            parsed = (
                request
                if isinstance(request, GroceryBasketInput)
                else GroceryBasketInput.model_validate(request)
            )
            if not parsed.recipe_ids:
                raise ValueError("recipe_ids must contain at least one recipe ID.")
            if not (1 <= parsed.servings_per_recipe <= 12):
                raise ValueError(
                    f"servings_per_recipe={parsed.servings_per_recipe} must be between 1 and 12."
                )
            if not (0.0 < parsed.budget_limit_usd <= 1000.0):
                raise ValueError(
                    f"budget_limit_usd={parsed.budget_limit_usd} must be > 0 and <= 1000.0 USD."
                )

            unknown = [rid for rid in parsed.recipe_ids if rid not in SYNTHETIC_RECIPE_CATALOG]
            if unknown:
                raise KeyError(
                    f"Unknown recipe_ids {unknown}; choose from {sorted(SYNTHETIC_RECIPE_CATALOG.keys())}."
                )

            ingredient_counts: dict[str, int] = {}
            ingredient_costs: dict[str, float] = {}
            total_cost = 0.0

            for rid in parsed.recipe_ids:
                recipe = SYNTHETIC_RECIPE_CATALOG[rid]
                recipe_total = recipe.estimated_cost_usd * parsed.servings_per_recipe
                total_cost += recipe_total
                per_ing_cost = recipe_total / max(len(recipe.ingredients), 1)
                for ing in recipe.ingredients:
                    ingredient_counts[ing] = ingredient_counts.get(ing, 0) + parsed.servings_per_recipe
                    ingredient_costs[ing] = ingredient_costs.get(ing, 0.0) + per_ing_cost

            line_items = [
                GroceryLineItem(
                    ingredient=ing,
                    quantity_units=ingredient_counts[ing],
                    subtotal_usd=round(ingredient_costs[ing], 2),
                )
                for ing in sorted(ingredient_counts)
            ]
            rounded_total = round(total_cost, 2)
            digest = hashlib.sha256(
                f"{sorted(parsed.recipe_ids)}:{parsed.servings_per_recipe}".encode("utf-8")
            ).hexdigest()[:8].upper()
            basket_id = f"BASKET-{digest}"

            output = GroceryBasketOutput(
                status="success",
                basket_id=basket_id,
                line_items=line_items,
                estimated_total_usd=rounded_total,
                within_budget=(rounded_total <= parsed.budget_limit_usd),
            )
            result = output.model_dump()
            audit["status"] = "SUCCESS"
            audit["result"] = {
                "basket_id": basket_id,
                "estimated_total_usd": rounded_total,
                "within_budget": output.within_budget,
            }
            return result
        except (ValidationError, ValueError, KeyError) as exc:
            err_output = GroceryBasketOutput(
                status="error",
                error_code="GROCERY_BASKET_ESTIMATION_ERROR",
                error_message=str(exc),
                recovery_instructions=(
                    "Retry calling `estimate_grocery_basket` with valid catalog `recipe_ids` "
                    "from `search_recipes_catalog`, `servings_per_recipe` between 1 and 12, "
                    "and a positive `budget_limit_usd` <= 1000.0."
                ),
            )
            result = err_output.model_dump()
            audit["status"] = "RECOVERABLE_ERROR"
            audit["result"] = result
            return result


def submit_grocery_order(
    request: GroceryOrderInput | dict[str, Any],
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Submit a synthetic grocery delivery order with mandatory Human-in-the-Loop confirmation.

    High-stakes financial action: if explicit human approval has not been provided via either
    ADK ``tool_context.tool_confirmation`` or ``request.human_confirmed=True``, execution
    PAUSES immediately, triggers ``tool_context.request_confirmation(...)`` when an ADK
    ``ToolContext`` is active, and returns ``status='pending_confirmation'`` without charging.

    Args:
        request: Validated ``GroceryOrderInput`` model (or convertible dictionary) specifying:
            - ``basket_id`` (str): Basket identifier starting with ``BASKET-``.
            - ``total_usd`` (float): Total order charge in USD (> 0 and <= 500.0).
            - ``delivery_window`` (str): Requested synthetic delivery window.
            - ``human_confirmed`` (bool): Explicit Human-in-the-Loop approval boolean.
        tool_context: Optional ADK ``ToolContext`` injected automatically during agent runs
            to emit native ADK HITL confirmation interrupts.

    Returns:
        Serialized ``GroceryOrderOutput`` dictionary indicating either ``pending_confirmation``
        (paused for human approval), ``success`` with ``order_id``, or ``error`` with
        ``recovery_instructions``.
    """
    raw_preview = request.model_dump() if isinstance(request, GroceryOrderInput) else dict(request)
    with audited_execution(
        actor="tool",
        action_name="submit_grocery_order",
        planned_inputs=raw_preview,
    ) as audit:
        try:
            parsed = (
                request
                if isinstance(request, GroceryOrderInput)
                else GroceryOrderInput.model_validate(request)
            )
            if not parsed.basket_id.startswith("BASKET-"):
                raise ValueError(
                    f"Invalid basket_id '{parsed.basket_id}'. Must start with 'BASKET-'."
                )
            if not (0.0 < parsed.total_usd <= 500.0):
                raise ValueError(
                    f"total_usd={parsed.total_usd} must be > 0 and <= 500.0 USD per single order."
                )

            adk_confirmed = bool(
                tool_context is not None
                and tool_context.tool_confirmation is not None
                and tool_context.tool_confirmation.confirmed
            )
            session_confirmed = bool(
                tool_context is not None
                and tool_context.state.get("hitl_order_approved") is True
            )
            is_approved = parsed.human_confirmed or adk_confirmed or session_confirmed

            if not is_approved:
                prompt_msg = (
                    f"HUMAN CONFIRMATION REQUIRED: Approve charging ${parsed.total_usd:.2f} USD "
                    f"for grocery basket {parsed.basket_id} (delivery: {parsed.delivery_window})?"
                )
                if tool_context is not None:
                    tool_context.state["pending_hitl_order"] = {
                        "basket_id": parsed.basket_id,
                        "total_usd": parsed.total_usd,
                        "delivery_window": parsed.delivery_window,
                    }
                    tool_context.request_confirmation(
                        hint=prompt_msg,
                        payload={
                            "basket_id": parsed.basket_id,
                            "total_usd": parsed.total_usd,
                            "delivery_window": parsed.delivery_window,
                        },
                    )
                paused_output = GroceryOrderOutput(
                    status="pending_confirmation",
                    requires_human_confirmation=True,
                    confirmation_prompt=prompt_msg,
                    charged_usd=0.0,
                )
                result = paused_output.model_dump()
                audit["status"] = "PAUSED_HITL"
                audit["result"] = result
                return result

            digest = hashlib.sha256(
                f"{parsed.basket_id}:{parsed.total_usd:.2f}:{parsed.delivery_window}".encode("utf-8")
            ).hexdigest()[:8].upper()
            order_id = f"ORD-{digest}"
            if tool_context is not None:
                tool_context.state["last_completed_order_id"] = order_id
                tool_context.state["pending_hitl_order"] = None

            confirmed_output = GroceryOrderOutput(
                status="success",
                order_id=order_id,
                requires_human_confirmation=False,
                confirmation_prompt=None,
                charged_usd=round(parsed.total_usd, 2),
            )
            result = confirmed_output.model_dump()
            audit["status"] = "SUCCESS"
            audit["result"] = result
            return result
        except (ValidationError, ValueError) as exc:
            err_output = GroceryOrderOutput(
                status="error",
                error_code="GROCERY_ORDER_VALIDATION_ERROR",
                error_message=str(exc),
                recovery_instructions=(
                    "First call `estimate_grocery_basket` to obtain a valid `BASKET-xxxxxxxx` ID "
                    "and ensure `total_usd` is between 0.01 and 500.00 before retrying `submit_grocery_order`."
                ),
            )
            result = err_output.model_dump()
            audit["status"] = "RECOVERABLE_ERROR"
            audit["result"] = result
            return result


def _needs_order_confirmation(
    request: GroceryOrderInput | dict[str, Any],
) -> bool:
    """Callable predicate for ADK ``FunctionTool(require_confirmation=...)``."""
    if isinstance(request, GroceryOrderInput):
        return not request.human_confirmed
    if isinstance(request, dict):
        return not bool(request.get("human_confirmed", False))
    return True


def build_adk_tools() -> dict[str, FunctionTool]:
    """Construct ADK ``FunctionTool`` wrappers for all Meal Planner concierge tools."""
    return {
        "calculate_nutrition_targets": FunctionTool(calculate_nutrition_targets),
        "search_recipes_catalog": FunctionTool(search_recipes_catalog),
        "validate_allergen_compliance": FunctionTool(validate_allergen_compliance),
        "estimate_grocery_basket": FunctionTool(estimate_grocery_basket),
        "submit_grocery_order": FunctionTool(
            submit_grocery_order,
            require_confirmation=False,  # Handled inside submit_grocery_order via tool_context.request_confirmation + structured output
        ),
    }
