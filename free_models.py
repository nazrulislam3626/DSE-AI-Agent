"""
free_models.py - Free alternatives to Claude for writing the daily brief.

  gemini : Google Gemini API free tier (needs a free GEMINI_API_KEY).
  ollama : a model running on this computer (no key, no cost, slower).

Gemini runs the same tool-use loop as agent.run_agent. The local model gets one short
prompt with the facts already looked up. Both return (report, stats).
Any failure is raised as RuntimeError, so agent.py falls back to the
figures-only brief.

Environment
  GEMINI_API_KEY         free key from https://aistudio.google.com/apikey
  GEMINI_MODEL           default "gemini-helium"
  GEMINI_FALLBACK_MODEL  default "gemini-3.5-flash-lite"; used when the first
                         model's free quota is used up or it is unavailable
  OLLAMA_MODEL           default "qwen3:4b"
  OLLAMA_HOST            default "http://localhost:11434"
  OLLAMA_NUM_CTX         default 4096
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import requests

log = logging.getLogger("agent")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MAX_TURNS = 12
MAX_OUTPUT_TOKENS = 32000  # includes the model's thinking tokens
GEMINI_TIMEOUT = 300
OLLAMA_TIMEOUT = 3600  # local models on a CPU can take many minutes
MAX_ATTEMPTS = 4
MAX_WAIT_SECONDS = 65


class ModelUnavailable(RuntimeError):
    """This model cannot serve the request now; another model might."""


def _env(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


def _openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style tool definitions to the function-calling format."""
    return [{
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": {k: v for k, v in t["input_schema"].items() if k != "additionalProperties"},
        },
    } for t in tools]


def _clean_report(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n?```", text, flags=re.DOTALL)
    return fenced.group(1).strip() if fenced else text


def _run_tool(toolbox: Any, name: str, raw_args: Any) -> str:
    try:
        args = json.loads(raw_args or "{}") if isinstance(raw_args, str) else dict(raw_args or {})
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
    except (ValueError, TypeError) as exc:
        return json.dumps({"error": f"Invalid tool arguments: {exc}"})
    payload, is_error = toolbox.dispatch(name, args)
    log.info("  tool %s(%s) -> %d chars%s", name, json.dumps(args), len(payload), " [error]" if is_error else "")
    return payload


def _new_stats(model: str) -> dict[str, Any]:
    return {"model": model, "served_by": model, "turns": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
def _error_message(resp: requests.Response) -> str:
    try:
        body = resp.json()
        body = body[0] if isinstance(body, list) and body else body
        return str(body["error"]["message"]).strip().splitlines()[0]
    except (ValueError, KeyError, TypeError, IndexError):
        return f"HTTP {resp.status_code}"


def _gemini_post(key: str, body: dict[str, Any]) -> dict[str, Any]:
    reason = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = 5.0 * 2 ** (attempt - 1)
        try:
            resp = requests.post(GEMINI_URL, json=body, timeout=GEMINI_TIMEOUT,
                                 headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException as exc:
            reason = f"Gemini API not reachable ({type(exc).__name__})"
        else:
            if resp.ok:
                return resp.json()
            reason = f"Gemini API error {resp.status_code}: {_error_message(resp)}"
            if resp.status_code == 404:
                raise ModelUnavailable(reason)
            if resp.status_code == 429:
                if "PerDay" in resp.text:
                    raise ModelUnavailable(f"Gemini free daily quota used up for {body['model']}")
                hint = re.search(r'retry in ([\d.]+)s|"retryDelay":\s*"([\d.]+)s"', resp.text)
                wait = float(hint.group(1) or hint.group(2)) + 1 if hint else 30.0
            elif resp.status_code < 500:
                raise RuntimeError(reason)  # bad key or bad request: retrying will not help
        if attempt < MAX_ATTEMPTS:
            wait = min(wait, MAX_WAIT_SECONDS)
            log.warning("%s - retrying in %.0fs", reason, wait)
            time.sleep(wait)
    raise ModelUnavailable(reason)


def _gemini_loop(key: str, model: str, system: str, prompt: str, tools: list[dict], toolbox: Any):
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    stats = _new_stats(model)
    for turn in range(1, MAX_TURNS + 1):
        stats["turns"] = turn
        data = _gemini_post(key, {
            "model": model, "messages": messages, "tools": tools, "max_tokens": MAX_OUTPUT_TOKENS,
            "tool_choice": "none" if turn == MAX_TURNS else "auto",
        })
        usage = data.get("usage") or {}
        stats["input_tokens"] += usage.get("prompt_tokens") or 0
        stats["output_tokens"] += usage.get("completion_tokens") or 0
        stats["served_by"] = data.get("model") or model
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls = message.get("tool_calls") or []
        log.info("Turn %d: %s, finish_reason=%s", turn, stats["served_by"], choice.get("finish_reason"))
        if not calls:
            return _finish(message.get("content"), choice.get("finish_reason") == "length", "Gemini"), stats
        # Echo the message unchanged: it carries thought signatures Gemini requires back.
        messages.append(message)
        for call in calls:
            stats["tool_calls"] += 1
            fn = call.get("function") or {}
            messages.append({"role": "tool", "tool_call_id": call.get("id"),
                             "content": _run_tool(toolbox, fn.get("name", ""), fn.get("arguments"))})
    raise RuntimeError("Gemini kept calling tools and never wrote the report.")


def run_gemini(system: str, prompt: str, tools: list[dict], toolbox: Any) -> tuple[str, dict[str, Any]]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    models = list(dict.fromkeys([_env("GEMINI_MODEL", "gemini-helium"),
                                 _env("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")]))
    for i, model in enumerate(models):
        try:
            return _gemini_loop(key, model, system, prompt, _openai_tools(tools), toolbox)
        except ModelUnavailable as exc:
            if i == len(models) - 1:
                raise
            log.warning("%s - starting again with %s", exc, models[i + 1])
    raise RuntimeError("No Gemini model configured.")


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
def _ollama_post(host: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        resp = requests.post(f"{host}/api/generate", json=body, timeout=OLLAMA_TIMEOUT)
    except requests.ConnectionError as exc:
        raise RuntimeError(f"Ollama is not running at {host}") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama request failed ({type(exc).__name__})") from exc
    if resp.status_code == 404:
        raise RuntimeError(f"Ollama model not installed; run: ollama pull {body['model']}")
    if not resp.ok:
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text[:80]}")
    return resp.json()


def run_ollama(prompt: str) -> tuple[str, dict[str, Any]]:
    """One short request with no tools: a CPU writes only a few words a second, so the
    agent looks everything up first and the local model only does the writing.

    Qwen 3 thinks aloud even when told not to and runs out of room, so for Qwen the reply is
    started for it: an empty thinking block, then the "# " of the headline."""
    host = _env("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    model = _env("OLLAMA_MODEL", "qwen3:4b")
    body: dict[str, Any] = {
        "model": model, "prompt": prompt, "stream": False,
        "options": {"num_ctx": int(_env("OLLAMA_NUM_CTX", "4096")), "num_predict": 900, "temperature": 0.2},
    }
    started = "qwen3" in model
    if started:
        body.update(raw=True, prompt=f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n# ")
        body["options"]["stop"] = ["<|im_end|>", "<|im_start|>", "</think>"]
    data = _ollama_post(host, body)
    stats = {**_new_stats(f"{model} (local)"), "turns": 1, "input_tokens": data.get("prompt_eval_count") or 0,
             "output_tokens": data.get("eval_count") or 0}
    text = _clean_report(("# " if started else "") + str(data.get("response") or "").strip())
    if data.get("done_reason") == "length" or not all(re.search(p, text, re.M) for p in (r"^# \S", r"^## A", r"^## B")):
        raise RuntimeError("the local model did not finish the report in the required layout")
    return text, stats


def _finish(content: Any, truncated: bool, provider: str) -> str:
    text = _clean_report(content if isinstance(content, str) else "")
    if not text:
        raise RuntimeError(f"{provider} returned no report text.")
    if truncated:
        log.warning("Report hit the output limit and may be truncated.")
        text += "\n\n> _Note: the report reached the output limit and may be truncated._"
    return text
