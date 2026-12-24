"""One-time step: for every law section, write 4 questions an ordinary person would ask that the section answers.

The laws say "gratification other than legal remuneration"; people say "bribe". Searching these questions as
well as the law text closes that gap without a model call when the app is used. The model sees only the section
itself, never the test questions. The questions are used for searching only and are never shown as law.

Run:  GEMINI_API_KEY=... python -m utils.plain_questions     then  python -m utils.search build
"""

from __future__ import annotations

import json
import os
import re
import time

from utils.search import PLAIN_QUESTIONS, load_sections

MODEL = "gemini-3.5-flash-lite"
BATCH = 15
SYSTEM = (
    "For each section of Pakistani law you are given, write 4 short questions in simple everyday English that a "
    "person with no legal training would ask and that this section answers. Use the words people use in daily "
    "life, not the words of the law: include at least one that describes a real situation in the first person "
    "('My ...'). Make the questions specific to this section, so they would not fit the sections around it. "
    "Do not mention section numbers or law names. Return the id of each section exactly as given."
)
SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "questions": {"type": "array", "items": {"type": "string"}}},
        "required": ["id", "questions"],
    },
}


def ask(client, batch: list[dict], models: list[str]) -> dict[str, list[str]]:
    from google.genai import types

    prompt = "\n\n".join(f"id: {s['id']}\n{s['law']}: {s['heading']}\n{s['text'][:1500]}" for s in batch)
    wanted = {s["id"] for s in batch}
    for model in models:
        try:
            res = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.3,
                                                   response_mime_type="application/json",
                                                   response_json_schema=SCHEMA),
            )
            found = {i["id"]: [q.strip() for q in i["questions"] if q.strip()][:4] for i in json.loads(res.text)}
            return {k: v for k, v in found.items() if k in wanted and v}
        except Exception as err:  # busy or out of quota: next model, then the next pass
            print(f"  {model}: {str(err)[:90]}", flush=True)
            time.sleep(3)
    return {}


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=60_000))
    available = [m.name.split("/")[-1] for m in client.models.list()]
    models = [MODEL] + sorted((m for m in available if re.fullmatch(r"gemini-[\d.]+-flash(-lite)?", m) and m != MODEL),
                              key=lambda m: "lite" not in m)
    print("models:", models)
    sections = load_sections()
    done = json.loads(PLAIN_QUESTIONS.read_text(encoding="utf-8")) if PLAIN_QUESTIONS.exists() else {}
    for attempt in range(8):
        todo = [s for s in sections if s["id"] not in done]
        if not todo:
            break
        print(f"pass {attempt + 1}: {len(todo)} sections left", flush=True)
        batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(3) as pool:
            for found in pool.map(lambda b: ask(client, b, models), batches):
                done.update(found)
        order = {s["id"]: n for n, s in enumerate(sections)}
        done = dict(sorted(done.items(), key=lambda kv: order[kv[0]]))
        PLAIN_QUESTIONS.write_text(json.dumps(done, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(done)}/{len(sections)} sections have questions")


if __name__ == "__main__":
    main()
