"""Claude client used for answer generation and for LLM-as-judge evaluation.

Uses structured outputs (``output_config.format``) so responses are always valid
JSON matching a schema, and server-side refusal fallbacks so a rare safety
decline is retried on a fallback model inside the same call.
"""

from __future__ import annotations

import json
from functools import lru_cache

import anthropic

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


@lru_cache
def _client() -> anthropic.Anthropic:
    # Key from ANTHROPIC_API_KEY (env or .env); if empty the SDK falls back to its own credential lookup.
    from docqa.config import get_settings

    key = get_settings().anthropic_api_key or None
    return anthropic.Anthropic(api_key=key, max_retries=3) if key else anthropic.Anthropic(max_retries=3)


def complete_json(
    *,
    system: str,
    user: str,
    schema: dict,
    model: str,
    effort: str = "medium",
    max_tokens: int = 16000,
) -> tuple[dict, str]:
    """Return (parsed_json, model_that_served_the_request)."""
    response = _client().beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        raise LLMError(f"Model declined the request (category={category}).")
    if response.stop_reason == "max_tokens":
        raise LLMError("Response hit max_tokens before finishing.")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise LLMError("No text block in model response.")
    return json.loads(text), response.model
