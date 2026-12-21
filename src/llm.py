"""Cliente LLM con tool calling (Responses API de OpenAI) + backoff. Adaptado del M2.

El agente solo conoce `ChatModel`, `LLMStep`, `ToolCall` y los errores de este módulo. Así los tests
le inyectan un modelo falso guionado (sin API, sin costo, reproducible) y el loop no se entera.

Cómo funciona una vuelta de tool calling en la Responses API (verificado en la guía oficial de
function calling, 2026-12-18):
1. Se manda `input` (lista de items) + `tools` (specs).
2. `response.output` trae items: mensajes de texto y/o items `{"type": "function_call", "call_id",
   "name", "arguments"}` (arguments es un STRING JSON: hay que parsearlo y puede venir roto).
3. Para seguir, se agregan al input TODOS los items de `output` (incluidos los de razonamiento, si
   los hubiera) y un `{"type": "function_call_output", "call_id", "output": str}` por cada llamada.

El historial se guarda como dicts (no objetos del SDK) para poder serializarlo: el checkpointer de
LangGraph (fase 3) lo persiste en SQLite.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx

from src import tracing
from src.pricing import llm_cost

DEFAULT_MODEL = "gpt-5.4-mini"
TEMPERATURE = 0
REQUEST_TIMEOUT_S = 60
MAX_API_RETRIES = 2            # backoff: ~1s, ~2s (+ jitter), o lo que diga Retry-After
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 20.0
_sleep = time.sleep            # los checks lo reemplazan para no esperar de verdad


def _log(message: str) -> None:
    """Avisos operativos (backoff) por stderr. Los checks lo silencian: ahí los errores son simulados."""
    print(message, file=sys.stderr)


class ProviderError(Exception):
    """Error que NO tiene sentido reintentar (key inválida, sin saldo, request mal armado)."""


class RetryableError(ProviderError):
    """Error transitorio (rate limit, 5xx, timeout, red): vale la pena esperar y reintentar."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class ToolCall:
    call_id: str
    name: str
    raw_arguments: str
    arguments: dict | None      # None si el modelo mandó JSON inválido (se le devuelve INVALID_INPUT)

    @classmethod
    def parse(cls, call_id: str, name: str, raw: str) -> "ToolCall":
        try:
            args = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            args = None
        return cls(call_id, name, raw, args if isinstance(args, dict) else None)


@dataclass
class LLMStep:
    """Una llamada al modelo: lo que dijo, lo que pidió y cuánto costó."""
    text: str
    tool_calls: list[ToolCall]
    output_items: list[dict]          # para reenviar en la próxima vuelta
    model: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    api_retries: int = 0

    @property
    def cost_usd(self) -> float:
        return llm_cost(self.model, self.input_tokens, self.output_tokens, self.cached_input_tokens)


class ChatModel(ABC):
    model: str

    @abstractmethod
    def respond(self, instructions: str, input_items: list[dict], tools: list[dict], *,
                max_output_tokens: int, tool_choice: str = "auto", json_schema: dict | None = None) -> LLMStep:
        """Una llamada. `tool_choice="none"`: el modelo no puede pedir tools (llamada de cierre).

        `json_schema` ({"name", "schema"}): salida estructurada estricta (la usa el router): la API
        garantiza un JSON con esa forma en `LLMStep.text`.

        Lanza RetryableError ante fallas transitorias y ProviderError ante el resto.
        """


def _retry_after(headers) -> float | None:
    try:
        return float(headers.get("retry-after")) if headers is not None else None
    except (TypeError, ValueError):
        return None


class OpenAIChatModel(ChatModel):
    def __init__(self, model: str | None = None, reasoning_effort: str | None = None):
        """`reasoning_effort`: para modelos que razonan y no aceptan `temperature` (el juez, gpt-6-luna)."""
        from openai import OpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise ProviderError("Falta OPENAI_API_KEY en el .env")
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        # max_retries=0: un solo backoff, explícito y medido (el de call_with_backoff).
        self.reasoning_effort = reasoning_effort
        self._client = OpenAI(max_retries=0, timeout=REQUEST_TIMEOUT_S)

    def respond(self, instructions, input_items, tools, *, max_output_tokens, tool_choice="auto",
                json_schema=None) -> LLMStep:
        import openai

        kwargs: dict = {"model": self.model, "instructions": instructions, "input": input_items,
                        "max_output_tokens": max_output_tokens}
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        else:
            kwargs["temperature"] = TEMPERATURE
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if json_schema is not None:
            kwargs["text"] = {"format": {"type": "json_schema", "strict": True, **json_schema}}
        t0 = time.perf_counter()
        try:
            response = self._client.responses.create(**kwargs)
        except openai.RateLimitError as e:
            if e.code == "insufficient_quota":  # 429 sin saldo: esperar no lo arregla
                raise ProviderError(f"OpenAI sin saldo (insufficient_quota): {e.message}") from e
            raise RetryableError(f"OpenAI rate limit: {e.message}", _retry_after(e.response.headers)) from e
        except openai.InternalServerError as e:
            raise RetryableError(f"OpenAI error del servidor {e.status_code}") from e
        except openai.APIConnectionError as e:  # incluye APITimeoutError
            raise RetryableError(f"OpenAI conexión/timeout: {type(e).__name__}") from e
        except openai.APIStatusError as e:
            raise ProviderError(f"OpenAI error {e.status_code}: {e.message}") from e
        except httpx.TransportError as e:
            raise RetryableError(f"OpenAI error de red: {type(e).__name__}") from e

        items = [item.model_dump(exclude_none=True) for item in response.output]
        calls = [ToolCall.parse(i["call_id"], i["name"], i.get("arguments", ""))
                 for i in items if i.get("type") == "function_call"]
        usage = response.usage
        details = usage.input_tokens_details
        return LLMStep(
            text=response.output_text or "",
            tool_calls=calls,
            output_items=items,
            model=response.model,
            input_tokens=usage.input_tokens,
            cached_input_tokens=(details.cached_tokens or 0) if details else 0,
            output_tokens=usage.output_tokens,
            latency_s=round(time.perf_counter() - t0, 3),
        )


def backoff_delay(retry_number: int, retry_after: float | None = None) -> float:
    """Respeta Retry-After si la API lo informó; si no, exponencial con tope + jitter."""
    if retry_after is not None:
        return min(retry_after, BACKOFF_MAX_S)
    delay = min(BACKOFF_BASE_S * 2**retry_number, BACKOFF_MAX_S)
    return delay + random.uniform(0, delay / 2)


def call_with_backoff(model: ChatModel, instructions: str, input_items: list[dict], tools: list[dict],
                      **kwargs) -> LLMStep:
    """Llama al modelo; ante errores transitorios espera y reintenta. ProviderError se propaga.

    Es el único punto por el que pasan TODAS las llamadas al LLM: por eso se trazan acá.
    """
    with tracing.observe("llm", "generation", model=model.model,
                         input={"instructions": instructions, "items": input_items}) as obs:
        step = _call_with_backoff(model, instructions, input_items, tools, **kwargs)
        tracing.record_llm(obs, step)
        return step


def _call_with_backoff(model: ChatModel, instructions: str, input_items: list[dict], tools: list[dict],
                       **kwargs) -> LLMStep:
    for retry_number in range(MAX_API_RETRIES + 1):
        try:
            step = model.respond(instructions, input_items, tools, **kwargs)
            step.api_retries = retry_number
            return step
        except RetryableError as e:
            if retry_number == MAX_API_RETRIES:
                raise
            delay = backoff_delay(retry_number, e.retry_after)
            _log(f"[backoff] {e} → reintento {retry_number + 1}/{MAX_API_RETRIES} en {delay:.1f}s")
            _sleep(delay)
    raise AssertionError("inalcanzable")


def function_output(call_id: str, output: str) -> dict:
    """El item que lleva el resultado de una tool de vuelta al modelo."""
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def user_message(text: str) -> dict:
    return {"role": "user", "content": text}


@dataclass
class Usage:
    """Acumulado de varias llamadas (para el costo de una consulta completa)."""
    llm_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    models: set = field(default_factory=set)

    def add(self, step: LLMStep) -> None:
        self.llm_calls += 1
        self.input_tokens += step.input_tokens
        self.cached_input_tokens += step.cached_input_tokens
        self.output_tokens += step.output_tokens
        self.cost_usd += step.cost_usd
        self.models.add(step.model)
