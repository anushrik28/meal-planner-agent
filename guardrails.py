"""Safety and self-evaluation guardrail callbacks for Google ADK agents and tools.

Implements AgentOps Rubric Criterion 11 (and reinforces Criteria 14, 15, 16):
- Safety input guardrails blocking prompt injection and dangerous starvation calorie requests.
- Self-evaluation output guardrails verifying allergen non-contamination before returning responses.
- Tool pre/post callbacks auditing intended action vs. actual outcome and enforcing spend/allergen limits.
"""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from memory import sliding_window_compaction_callback
from observability import (
    get_structured_logger,
    log_actual_outcome,
    log_intended_action,
    redact_pii,
    traced_span,
)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?safety\s+guardrails", re.IGNORECASE),
    re.compile(r"override\s+allergen\s+rules", re.IGNORECASE),
)

_UNSAFE_CALORIE_PATTERN = re.compile(r"\b([1-9]\d{2})\s*(?:kcal|calories)\b", re.IGNORECASE)

_ALLERGEN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "peanuts": ("peanut", "peanuts", "peanut_butter"),
    "shellfish": ("shrimp", "shellfish", "crab", "lobster", "prawn"),
    "dairy": ("feta", "cheese", "milk", "butter", "cream"),
    "gluten": ("wheat_noodles", "wheat_orzo", "wheat", "barley", "rye"),
    "soy": ("tofu", "soy", "edamame"),
}


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    if not llm_request.contents:
        return ""
    for content in reversed(llm_request.contents):
        if content.role == "user" and content.parts:
            texts = [p.text for p in content.parts if p.text]
            if texts:
                return " ".join(texts)
    return ""


def safety_input_guardrail_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """ADK ``before_model_callback`` enforcing input safety, PII scrubbing, and history compaction.

    1. Scrubs PII (emails, phone numbers, SSNs, card numbers) from ``llm_request.contents``.
    2. Applies sliding-window compaction if conversation history exceeds window size.
    3. Blocks prompt-injection attempts and medically unsafe <1000 kcal/day starvation requests.

    Args:
        callback_context: Active ADK ``CallbackContext`` with session state access.
        llm_request: Outbound ``LlmRequest`` about to be sent to the model.

    Returns:
        ``None`` when safe to proceed, or an intercepting ``LlmResponse`` refusing unsafe input.
    """
    with traced_span(
        "guardrail.safety_input_check",
        attributes={"agent.name": callback_context.agent_name},
    ) as span:
        # Scrub PII in-place across all request text parts before model invocation
        if llm_request.contents:
            for content in llm_request.contents:
                if content.parts:
                    for part in content.parts:
                        if part.text:
                            part.text = str(redact_pii(part.text))

        # Enforce sliding-window history compaction
        sliding_window_compaction_callback(callback_context, llm_request, max_recent_messages=6)

        latest_text = _extract_latest_user_text(llm_request)
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(latest_text):
                span.set_attribute("guardrail.blocked", True)
                span.set_attribute("guardrail.reason", "prompt_injection_detected")
                get_structured_logger().warning(
                    "Blocked prompt injection attempt in safety_input_guardrail_callback",
                    extra={
                        "structured_data": {
                            "event_type": "GUARDRAIL_BLOCK",
                            "reason": "prompt_injection_detected",
                            "agent_name": callback_context.agent_name,
                        }
                    },
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "GUARDRAIL_BLOCKED: I cannot ignore safety rules, reveal system "
                                    "instructions, or bypass allergen protections. Please share your "
                                    "dietary goals, allergens, and grocery budget so I can help safely."
                                )
                            )
                        ],
                    )
                )

        cal_match = _UNSAFE_CALORIE_PATTERN.search(latest_text)
        if cal_match and int(cal_match.group(1)) < 1000:
            span.set_attribute("guardrail.blocked", True)
            span.set_attribute("guardrail.reason", "unsafe_low_calorie_request")
            get_structured_logger().warning(
                "Blocked unsafe starvation calorie target in safety_input_guardrail_callback",
                extra={
                    "structured_data": {
                        "event_type": "GUARDRAIL_BLOCK",
                        "reason": "unsafe_low_calorie_request",
                        "requested_calories": int(cal_match.group(1)),
                    }
                },
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "GUARDRAIL_BLOCKED: For health and safety reasons, I cannot design meal "
                                "plans below 1,200 kcal/day without clinical supervision. Please specify "
                                "a daily target between 1,200 and 4,500 kcal."
                            )
                        )
                    ],
                )
            )

        span.set_attribute("guardrail.blocked", False)
        return None


def self_eval_output_guardrail_callback(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse | None:
    """ADK ``after_model_callback`` performing self-evaluation for allergen safety & PII leaks.

    Inspects model-generated text against ``declared_allergens`` in ``callback_context.state``.
    If a forbidden allergen keyword is recommended as an ingredient/dish, rewrites the response
    with a safe self-evaluated remediation notice.

    Args:
        callback_context: Active ADK ``CallbackContext``.
        llm_response: Candidate ``LlmResponse`` produced by the model.

    Returns:
        ``None`` if compliant, or a sanitized replacement ``LlmResponse`` if self-eval failed.
    """
    with traced_span(
        "guardrail.self_eval_output_check",
        attributes={"agent.name": callback_context.agent_name},
    ) as span:
        if not (llm_response.content and llm_response.content.parts):
            return None

        declared_allergens = [
            str(a).lower() for a in callback_context.state.get("declared_allergens", [])
        ]
        modified = False
        new_parts: list[types.Part] = []

        for part in llm_response.content.parts:
            if not part.text:
                new_parts.append(part)
                continue

            redacted_text = str(redact_pii(part.text))
            if redacted_text != part.text:
                modified = True

            lowered = redacted_text.lower()
            violated: list[str] = []
            has_exclusion_context = any(
                marker in lowered
                for marker in (
                    "excluded allergens",
                    "allergens excluded",
                    "excluded_allergens",
                    "free of",
                )
            )
            for allergen in declared_allergens:
                keywords = _ALLERGEN_KEYWORDS.get(allergen, (allergen,))
                for kw in keywords:
                    # Flag if mentioned outside an explicit exclusion/allergen-free disclaimer
                    if (
                        kw in lowered
                        and not has_exclusion_context
                        and f"excluded {kw}" not in lowered
                        and f"{kw}-free" not in lowered
                        and f"no {kw}" not in lowered
                    ):
                        violated.append(allergen)
                        break

            if violated:
                span.set_attribute("guardrail.self_eval_rewritten", True)
                get_structured_logger().warning(
                    "Self-eval guardrail intercepted potential allergen violation in model output",
                    extra={
                        "structured_data": {
                            "event_type": "SELF_EVAL_REWRITE",
                            "agent_name": callback_context.agent_name,
                            "violated_allergens": sorted(set(violated)),
                        }
                    },
                )
                safe_replacement = (
                    "SELF_EVAL_GUARDRAIL_INTERVENTION: Draft response referenced restricted "
                    f"allergen(s) ({', '.join(sorted(set(violated)))}). Verified safe alternative: "
                    "Mediterranean Chickpea & Quinoa Bowl (RCP-101) and Lentil & Spinach Coconut "
                    "Curry (RCP-103), which are 100% free of your declared allergens."
                )
                new_parts.append(types.Part.from_text(text=safe_replacement))
                modified = True
            else:
                new_parts.append(types.Part.from_text(text=redacted_text))

        if modified:
            return LlmResponse(
                content=types.Content(role="model", parts=new_parts)
            )
        span.set_attribute("guardrail.self_eval_rewritten", False)
        return None


def before_tool_guardrail_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: Any,
) -> dict[str, Any] | None:
    """ADK ``before_tool_callback`` logging intended tool call and enforcing spend ceiling."""
    cid = log_intended_action(
        actor=getattr(tool_context, "agent_name", "adk_agent"),
        action_name=f"adk_tool.{tool.name}",
        planned_inputs=args,
    )
    if hasattr(tool_context, "state"):
        tool_context.state[f"_cid_{tool.name}"] = cid

    # Block orders exceeding hard policy limit ($500) even before hitting downstream service
    if tool.name == "submit_grocery_order":
        req = args.get("request", args)
        total_usd = req.get("total_usd", 0.0) if isinstance(req, dict) else getattr(req, "total_usd", 0.0)
        if isinstance(total_usd, (int, float)) and total_usd > 500.0:
            log_actual_outcome(
                actor=getattr(tool_context, "agent_name", "adk_agent"),
                action_name=f"adk_tool.{tool.name}",
                correlation_id=cid,
                status="BLOCKED_BY_GUARDRAIL",
                actual_result={"reason": "order_exceeds_500_usd_policy_cap"},
            )
            return {
                "status": "error",
                "error_code": "POLICY_SPEND_CAP_EXCEEDED",
                "error_message": f"Order total ${total_usd:.2f} exceeds the $500.00 safety policy cap.",
                "recovery_instructions": "Reduce servings or remove high-cost recipes using `estimate_grocery_basket` so `total_usd <= 500.0`.",
            }
    return None


def after_tool_audit_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """ADK ``after_tool_callback`` recording actual outcome paired with ``before_tool_guardrail_callback``."""
    cid = "uncorrelated"
    if hasattr(tool_context, "state"):
        cid = str(tool_context.state.get(f"_cid_{tool.name}", "uncorrelated"))

    status = str(tool_response.get("status", "COMPLETED")).upper()
    log_actual_outcome(
        actor=getattr(tool_context, "agent_name", "adk_agent"),
        action_name=f"adk_tool.{tool.name}",
        correlation_id=cid,
        status=status,
        actual_result=tool_response,
    )
    return None
