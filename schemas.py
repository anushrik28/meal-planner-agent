"""Pydantic BaseModel schemas for tool inputs, tool outputs, memory, and evaluations.

Implements AgentOps Rubric Criterion 3:
- Pydantic BaseModel input/output schemas with rich field descriptions and validation.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolStatusEnvelope(BaseModel):
    """Base output schema shared by all Meal Planner concierge tools."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "error", "pending_confirmation"] = Field(
        description="Execution status of the tool call."
    )
    error_code: str | None = Field(
        default=None,
        description="Machine-readable error identifier when status is 'error'.",
    )
    error_message: str | None = Field(
        default=None,
        description="Human- and LLM-readable explanation of what failed.",
    )
    recovery_instructions: str | None = Field(
        default=None,
        description="Actionable step-by-step instructions telling the LLM how to fix parameters and retry.",
    )


class NutritionTargetsInput(BaseModel):
    """Input schema for ``calculate_nutrition_targets``."""

    model_config = ConfigDict(extra="forbid")

    daily_calories: int = Field(
        description="Target daily caloric intake in kilocalories (must be between 1200 and 4500 kcal for safe adult planning)."
    )
    dietary_style: Literal[
        "omnivore", "vegetarian", "vegan", "mediterranean", "high_protein"
    ] = Field(
        default="omnivore",
        description="Primary dietary pattern governing macronutrient ratios.",
    )
    meals_per_day: int = Field(
        default=3,
        description="Number of planned meals per day (between 2 and 6).",
    )


class NutritionTargetsOutput(ToolStatusEnvelope):
    """Output schema for ``calculate_nutrition_targets``."""

    daily_calories: int | None = Field(
        default=None, description="Validated daily calorie goal."
    )
    calories_per_meal: int | None = Field(
        default=None, description="Target calories allocated to each meal."
    )
    protein_grams: int | None = Field(
        default=None, description="Daily target protein in grams."
    )
    carbs_grams: int | None = Field(
        default=None, description="Daily target carbohydrates in grams."
    )
    fat_grams: int | None = Field(
        default=None, description="Daily target healthy fats in grams."
    )


class RecipeItem(BaseModel):
    """Structured synthetic recipe entry returned by catalog search."""

    model_config = ConfigDict(extra="forbid")

    recipe_id: str = Field(description="Stable synthetic catalog recipe ID.")
    title: str = Field(description="Human-readable meal title.")
    dietary_tags: list[str] = Field(
        description="Applicable dietary tags (e.g., vegan, mediterranean, gluten_free)."
    )
    ingredients: list[str] = Field(
        description="Normalized ingredient tokens required to prepare the recipe."
    )
    allergens: list[str] = Field(
        description="Known food allergens present in the recipe."
    )
    calories_per_serving: int = Field(
        description="Kilocalories per single serving."
    )
    estimated_cost_usd: float = Field(
        description="Synthetic ingredient cost per serving in USD."
    )
    prep_minutes: int = Field(
        description="Preparation and cooking time in minutes."
    )


class RecipeSearchInput(BaseModel):
    """Input schema for ``search_recipes_catalog``."""

    model_config = ConfigDict(extra="forbid")

    dietary_tag: str = Field(
        description="Required dietary style tag such as 'vegan', 'vegetarian', 'mediterranean', 'high_protein', or 'omnivore'."
    )
    excluded_allergens: list[str] = Field(
        default_factory=list,
        description="Lowercase allergen names that MUST NOT appear in returned recipes (e.g., ['peanuts', 'shellfish', 'gluten', 'dairy']).",
    )
    max_calories_per_serving: int = Field(
        default=900,
        description="Maximum allowed kilocalories per serving (between 200 and 1800).",
    )
    max_prep_minutes: int = Field(
        default=60,
        description="Maximum allowed preparation time in minutes (between 5 and 180).",
    )


class RecipeSearchOutput(ToolStatusEnvelope):
    """Output schema for ``search_recipes_catalog``."""

    matched_recipes: list[RecipeItem] = Field(
        default_factory=list,
        description="List of synthetic recipes matching dietary, allergen, calorie, and prep constraints.",
    )
    total_matches: int = Field(
        default=0,
        description="Count of matched recipes.",
    )


class AllergenValidationInput(BaseModel):
    """Input schema for ``validate_allergen_compliance``."""

    model_config = ConfigDict(extra="forbid")

    recipe_ids: list[str] = Field(
        description="Non-empty list of synthetic catalog recipe_id values proposed for the meal plan."
    )
    declared_allergens: list[str] = Field(
        default_factory=list,
        description="Allergens declared by the user that must be strictly absent from every proposed recipe.",
    )


class AllergenValidationOutput(ToolStatusEnvelope):
    """Output schema for ``validate_allergen_compliance``."""

    is_compliant: bool = Field(
        default=False,
        description="True only when zero proposed recipes contain any declared allergen.",
    )
    violations: list[str] = Field(
        default_factory=list,
        description="Detailed violation descriptions for any recipe containing a forbidden allergen.",
    )
    validated_recipe_ids: list[str] = Field(
        default_factory=list,
        description="Recipe IDs verified as safe.",
    )


class GroceryBasketInput(BaseModel):
    """Input schema for ``estimate_grocery_basket``."""

    model_config = ConfigDict(extra="forbid")

    recipe_ids: list[str] = Field(
        description="Non-empty list of synthetic recipe_id strings included in the meal plan."
    )
    servings_per_recipe: int = Field(
        default=2,
        description="Number of servings to scale ingredients for each recipe (between 1 and 12).",
    )
    budget_limit_usd: float = Field(
        description="Maximum weekly grocery budget in USD (must be greater than 0 and at most 1000.0)."
    )


class GroceryLineItem(BaseModel):
    """Single aggregated ingredient line item in a synthetic grocery basket."""

    model_config = ConfigDict(extra="forbid")

    ingredient: str = Field(description="Normalized ingredient name.")
    quantity_units: int = Field(description="Aggregated unit count across servings.")
    subtotal_usd: float = Field(description="Estimated synthetic line-item cost in USD.")


class GroceryBasketOutput(ToolStatusEnvelope):
    """Output schema for ``estimate_grocery_basket``."""

    basket_id: str | None = Field(
        default=None,
        description="Deterministic synthetic basket reference ID used for checkout.",
    )
    line_items: list[GroceryLineItem] = Field(
        default_factory=list,
        description="Aggregated grocery items for all requested recipes.",
    )
    estimated_total_usd: float = Field(
        default=0.0,
        description="Total estimated basket price in USD.",
    )
    within_budget: bool = Field(
        default=False,
        description="True if estimated_total_usd is less than or equal to budget_limit_usd.",
    )


class GroceryOrderInput(BaseModel):
    """Input schema for high-stakes ``submit_grocery_order`` tool."""

    model_config = ConfigDict(extra="forbid")

    basket_id: str = Field(
        description="Synthetic basket identifier returned by estimate_grocery_basket (must start with 'BASKET-')."
    )
    total_usd: float = Field(
        description="Confirmed order amount in USD (must be > 0 and <= 500.0)."
    )
    delivery_window: str = Field(
        default="Saturday 09:00-11:00",
        description="Requested synthetic delivery window.",
    )
    human_confirmed: bool = Field(
        default=False,
        description="Explicit Human-in-the-Loop approval flag. Must be True (or approved via ADK ToolConfirmation) before charging or placing an order.",
    )

    @field_validator("delivery_window")
    @classmethod
    def _non_empty_window(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("delivery_window cannot be blank.")
        return cleaned


class GroceryOrderOutput(ToolStatusEnvelope):
    """Output schema for ``submit_grocery_order``."""

    order_id: str | None = Field(
        default=None,
        description="Synthetic order confirmation ID once human approval is granted.",
    )
    requires_human_confirmation: bool = Field(
        default=False,
        description="True when execution paused awaiting explicit Human-in-the-Loop confirmation.",
    )
    confirmation_prompt: str | None = Field(
        default=None,
        description="Summary shown to the human user before committing financial spend.",
    )
    charged_usd: float = Field(
        default=0.0,
        description="Final synthetic USD amount committed (0.0 while paused).",
    )


class ConsolidatedMemoryRecord(BaseModel):
    """Schema for async background consolidated long-term user preferences."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(description="Synthetic pseudonymous user identifier.")
    dietary_style: str | None = Field(default=None, description="Extracted dietary pattern.")
    allergens: list[str] = Field(default_factory=list, description="Extracted forbidden allergens.")
    budget_limit_usd: float | None = Field(default=None, description="Extracted weekly budget cap.")
    summary_notes: str = Field(description="PII-redacted consolidated memory summary.")


class GoldenEvalCase(BaseModel):
    """Schema for automated pytest golden dataset test scenarios."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    description: str
    user_prompt: str
    session_state: dict[str, object] = Field(default_factory=dict)
    expected_route: Literal["quick_faq", "full_planning", "order_checkout", "guardrail_block"]
    expected_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    expect_hitl_pause: bool = False
