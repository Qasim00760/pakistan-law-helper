"""Language model calls: Gemini first, Groq as the backup when Gemini is out of quota or busy.

Both are asked for JSON that follows ANSWER_SCHEMA, at a low temperature. Keys come from environment
variables or Streamlit secrets, never from the code.
"""

from __future__ import annotations

import json
import os
import re
import time

import requests

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_found", "refused"]},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"law": {"type": "string"}, "year": {"type": "integer"}, "section": {"type": "string"}},
                "required": ["law", "year", "section"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}

TEMPERATURE = 0.1
GROQ_MODEL_DEFAULT = "openai/gpt-oss-120b"


class ModelError(Exception):
    pass


def secret(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        try:
            import streamlit as st

            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return value


# ---------------------------------------------------------------- Gemini

_gemini_model: str | None = None


def _rank_flash(names: list[str]) -> list[str]:
    """Newest plain Flash model first; skip lite, image, audio, live and preview variants where possible."""
    keep = [n.split("/")[-1] for n in names if re.fullmatch(r"(models/)?gemini-\d+(\.\d+)?-flash(-latest)?", n)]
    version = lambda n: tuple(int(x) for x in re.findall(r"\d+", n.split("-flash")[0]))
    return sorted(set(keep), key=version, reverse=True)


def _gemini_candidates(client) -> list[str]:
    global _gemini_model
    if _gemini_model:
        return [_gemini_model]
    configured = secret("GEMINI_MODEL")
    if configured:
        return [configured]
    try:
        names = [m.name for m in client.models.list()]
        ranked = _rank_flash(names)
    except Exception:
        ranked = []
    return ranked[:2] or ["gemini-flash-latest", "gemini-2.5-flash"]


def ask_gemini(system: str, prompt: str) -> tuple[dict, str]:
    global _gemini_model
    key = secret("GEMINI_API_KEY")
    if not key:
        raise ModelError("no GEMINI_API_KEY")
    from google import genai
    from google.genai import types

    # Without a timeout a slow or overloaded Gemini call can hang the page; after 25 s we move on to Groq.
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=25_000))
    last = None
    for model in _gemini_candidates(client):
        try:
            res = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=TEMPERATURE,
                    response_mime_type="application/json",
                    response_json_schema=ANSWER_SCHEMA,
                ),
            )
            _gemini_model = model
            return json.loads(res.text), f"gemini/{model}"
        except Exception as err:  # quota, overload, unknown model: try the next one, then Groq
            last = err
            if "timed out" in str(err).lower() or "timeout" in type(err).__name__.lower():
                break  # a second Gemini model would most likely be just as slow
    raise ModelError(f"Gemini failed: {str(last)[:200]}")


# ---------------------------------------------------------------- Groq

def ask_groq(system: str, prompt: str) -> tuple[dict, str]:
    key = secret("GROQ_API_KEY")
    if not key:
        raise ModelError("no GROQ_API_KEY")
    model = secret("GROQ_MODEL") or GROQ_MODEL_DEFAULT
    body = {
        "model": model,
        "temperature": TEMPERATURE,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": ANSWER_SCHEMA}},
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    for attempt in range(2):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=60,
        )
        if r.status_code == 429 and attempt == 0:
            time.sleep(min(float(r.headers.get("retry-after", 5)), 10))
            continue
        if not r.ok:
            raise ModelError(f"Groq {r.status_code}: {r.text[:200]}")
        return json.loads(r.json()["choices"][0]["message"]["content"]), f"groq/{model}"
    raise ModelError("Groq is rate limiting")


# When a provider fails (no key, quota used up, timeout) it is skipped for a few minutes, so every
# question does not wait for the same failure again.
_down_until: dict[str, float] = {}
SKIP_SECONDS = 600


def ask(system: str, prompt: str) -> tuple[dict, str]:
    """Gemini, then Groq. Returns (parsed JSON, model name)."""
    errors = []
    providers = [("gemini", ask_gemini), ("groq", ask_groq)]
    live = [p for p in providers if _down_until.get(p[0], 0) < time.time()] or providers
    for name, fn in live:
        start = time.time()
        try:
            out = fn(system, prompt)
            print(f"[llm] {name} ok in {time.time() - start:.1f}s", flush=True)
            return out
        except ModelError as err:
            print(f"[llm] {name} failed in {time.time() - start:.1f}s: {err}", flush=True)
            _down_until[name] = time.time() + SKIP_SECONDS
            errors.append(str(err))
    raise ModelError("No language model is available right now. " + " | ".join(errors))
