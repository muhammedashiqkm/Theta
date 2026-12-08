"""Where marking talks to a model. One small structured request per check.

Marking and the report texts ask Claude; the Student Analysis asks `analysis_model`
("claude-*" → Anthropic, "gemini-*" → Google). Both get the same JSON schema.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

import anthropic
import httpx
from fastapi import Depends
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.config import Settings, get_settings
from app.core.errors import BadGateway, ServiceUnavailable
from app.generation.writer import FALLBACK_BETA, _client, _genai_client, provider_of

log = logging.getLogger(__name__)

Effort = Literal["low", "medium", "high"]

# Room for Claude's thinking plus a small JSON answer; a marking reply is short.
MAX_TOKENS = 16000


class MarkRefused(Exception):
    """The model declined this text (a policy decline, not an outage)."""


@dataclass(frozen=True)
class MarkReply:
    data: dict
    model: str


class Marker(Protocol):
    async def ask(self, system: str, prompt: str, schema: dict, effort: Effort, timeout: float,
                  quick: bool = False) -> MarkReply: ...


class ClaudeMarker:
    def __init__(self, client: anthropic.AsyncAnthropic, model: str, quick_model: str = ""):
        self._client = client
        self._model = model
        self._quick_model = quick_model

    async def ask(self, system: str, prompt: str, schema: dict, effort: Effort, timeout: float,
                  quick: bool = False) -> MarkReply:
        """`quick`: the fast first check, on the quick model. It has no server-side refusal
        fallback, so it is sent without one; a decline there goes to the careful check."""
        client = self._client.with_options(timeout=timeout, max_retries=1)
        output_config = {"effort": effort, "format": {"type": "json_schema", "schema": schema}}
        try:
            if quick and self._quick_model:
                message = await client.messages.create(
                    model=self._quick_model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                    output_config=output_config,
                )
            else:
                message = await client.beta.messages.create(
                    model=self._model,
                    max_tokens=MAX_TOKENS,
                    betas=[FALLBACK_BETA],
                    fallbacks="default",
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                    output_config=output_config,
                )
        except anthropic.RateLimitError as exc:
            log.warning("Claude rate limit while marking (request %s)", exc.request_id)
            raise ServiceUnavailable("Claude is busy right now; the answer will be marked shortly.") from None
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            log.error("Claude refused the API key: %s (request %s)", exc.status_code, exc.request_id)
            raise ServiceUnavailable("The Anthropic API key on the Theta server was not accepted.") from None
        except anthropic.APIStatusError as exc:
            log.warning("Claude answered %s while marking (request %s)", exc.status_code, exc.request_id)
            raise BadGateway(f"Claude could not mark the answer (error {exc.status_code}).") from None
        except anthropic.APIConnectionError as exc:
            log.warning("Claude unreachable while marking: %s", type(exc).__name__)
            raise BadGateway("Claude could not be reached.") from None

        if message.stop_reason == "refusal":
            category = message.stop_details.category if message.stop_details else None
            log.info("Claude declined to mark (category %s, request %s)", category, getattr(message, "_request_id", None))
            raise MarkRefused()
        if message.stop_reason == "max_tokens":
            raise BadGateway("Claude's marking came back cut off.")

        text = next((block.text for block in message.content if block.type == "text"), None)
        try:
            data = json.loads(text) if text else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            log.warning("Claude's marking was not the expected JSON (request %s)", getattr(message, "_request_id", None))
            raise BadGateway("Claude's marking could not be read.")
        return MarkReply(data, message.model)


class GeminiMarker:
    """Gemini, asked for the same JSON schema. It decides itself how long to think, so
    `effort` and `quick` are not passed on."""

    def __init__(self, client: genai.Client, model: str):
        self._client = client
        self._model = model

    async def ask(self, system: str, prompt: str, schema: dict, effort: Effort, timeout: float,
                  quick: bool = False) -> MarkReply:
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=MAX_TOKENS,
            response_mime_type="application/json",
            response_json_schema=schema,
            # No tools are offered, and the SDK warns when its function-calling loop is left on.
            automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            async with asyncio.timeout(timeout):
                response = await self._client.aio.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
        except genai_errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status == 429:
                log.warning("Gemini rate limit")
                raise ServiceUnavailable("Gemini is busy right now. Try again in a minute.") from None
            # Google answers 400, not 401, to a wrong key.
            if status in (401, 403) or (status == 400 and "api key" in str(exc).lower()):
                log.error("Gemini refused the API key: %s", status)
                raise ServiceUnavailable("The Google API key on the Theta server was not accepted.") from None
            log.warning("Gemini answered %s", status)
            raise BadGateway(f"Gemini could not write the text (error {status}). Try again.") from None
        except (httpx.HTTPError, OSError) as exc:  # no connection, or longer than `timeout`
            log.warning("Gemini unreachable: %s", type(exc).__name__)
            raise BadGateway("Gemini could not be reached. Try again.") from None

        # A blocked prompt comes back with no candidate; a truncated one with MAX_TOKENS.
        candidate = (response.candidates or [None])[0]
        reason = getattr(candidate, "finish_reason", None)
        reason_name = getattr(reason, "name", str(reason) if reason else "")
        if candidate is None or reason_name in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            log.info("Gemini declined (%s)", reason_name or "no candidate")
            raise MarkRefused()
        if reason_name == "MAX_TOKENS":
            raise BadGateway("Gemini's text came back cut off.")

        try:
            data = json.loads(response.text) if response.text else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            log.warning("Gemini's answer was not the expected JSON")
            raise BadGateway("Gemini's answer could not be read. Try again.")
        return MarkReply(data, response.model_version or self._model)


def get_marker(settings: Annotated[Settings, Depends(get_settings)]) -> Marker:
    if not settings.anthropic_api_key:
        raise ServiceUnavailable("Marking is not set up on this server: it has no Anthropic API key.")
    return ClaudeMarker(_client(settings.anthropic_api_key), settings.marking_model, settings.marking_quick_model)


def get_analysis_marker(settings: Annotated[Settings, Depends(get_settings)]) -> Marker:
    """The model that writes the Student Analysis."""
    if provider_of(settings.analysis_model) == "google":
        if not settings.google_api_key:
            raise ServiceUnavailable("Student analysis with Gemini is not set up on this server: it has no Google API key.")
        return GeminiMarker(_genai_client(settings.google_api_key), settings.analysis_model)
    if not settings.anthropic_api_key:
        raise ServiceUnavailable("Student analysis with Claude is not set up on this server: it has no Anthropic API key.")
    return ClaudeMarker(_client(settings.anthropic_api_key), settings.analysis_model)
