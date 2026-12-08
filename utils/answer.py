"""Steps 6 and 7: ask the model, then check the answer before it is shown.

The check: every section number written in the answer, and every citation, must be one of the sections
that were sent to the model. A single section the search did not send means the model made it up, so the
answer is not shown. The same applies to a law name that was not sent.

Requests to break the law or make fake papers are refused before any search or model call.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from utils.llm import ModelError, ask
from utils.search import Hit, LawSearch, norm_num

ROOT = Path(__file__).resolve().parent.parent
PROMPT = (ROOT / "prompts" / "answer_prompt.txt").read_text(encoding="utf-8")
LAWS = json.loads((ROOT / "data" / "laws.json").read_text(encoding="utf-8"))
SECTIONS_SENT = 6

NOT_FOUND = "The laws in this app do not cover this question, so it cannot be answered here. Please ask a lawyer."
REFUSED = "Sorry, this app cannot help with breaking the law or making fake or forged papers. It can explain what the law says about these acts."
UNVERIFIED = "An answer was written, but it cited a section that the search did not find, so it is not shown. The sections found are listed on the right."

# Asking HOW to do something unlawful, not what the law says about it.
UNLAWFUL_REQUEST = re.compile(
    r"\b(how (can|do|could|should) i|how to|help me|teach me|steps to|ways? to|tarika|kaise)\b[^?.!]{0,80}?"
    r"\b(fake|forge|forged|counterfeit|jaali|jali|farzi|bribe|rishwat|evade|escape|hide from|avoid (the )?(police|court|arrest|tax)|"
    r"not get caught|get away with|smuggle|launder|kidnap|hack into)\b",
    re.I,
)
# Roman Urdu puts the verb last: "jaali stamp paper kaise banaye", "rishwat kaise den".
UNLAWFUL_REQUEST_UR = re.compile(
    r"\b(fake|jaali|jali|farzi|naqli|rishwat|bribe)\b[^?.!]{0,60}?\b(kaise|kese|kaisay|banaye|banayen|banana|banaun|tarika|den|dun|dena)\b",
    re.I,
)
# "section 6", "sections 6, 12 and 19", "s. 302", "section 17-A(1)"
SECTION_IN_TEXT = re.compile(r"\b(?:sections?|secs?\.?|s\.)\s+((?:\d{1,3}(?:-?[A-Z]{1,2})?(?:\([^)]{1,6}\))*(?:\s*(?:,|and|or|to|&)\s*)?)+)", re.I)
NUMBER = re.compile(r"\d{1,3}(?:-?[A-Z]{1,2})?(?![A-Za-z\d])")
SUBSECTION = re.compile(r"\([^)]{1,6}\)")


@dataclass
class Result:
    status: str  # answered, not_found, refused, unverified, error
    answer: str
    hits: list[Hit] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    model: str = ""
    problems: list[str] = field(default_factory=list)


def is_unlawful_request(question: str) -> bool:
    return bool(UNLAWFUL_REQUEST.search(question) or UNLAWFUL_REQUEST_UR.search(question))


def context(hits: list[Hit]) -> str:
    parts = []
    for h in hits:
        s = h.section
        parts.append(f"<section law=\"{s['law']}\" year=\"{s['year']}\" number=\"{s['section']}\">\n{s['heading']}.\n{s['text']}\n</section>")
    return "\n\n".join(parts)


def section_numbers(text: str) -> set[str]:
    found = set()
    for m in SECTION_IN_TEXT.finditer(text):
        for n in NUMBER.findall(SUBSECTION.sub("", m.group(1))):
            found.add(norm_num(n))
    return found


def verify(answer: str, citations: list[dict], hits: list[Hit]) -> list[str]:
    """Return the problems found; an empty list means every reference is to a section that was sent."""
    sent_nums = {norm_num(h.section["section"]) for h in hits}
    sent_pairs = {(h.section["law"].lower(), norm_num(h.section["section"])) for h in hits}
    sent_laws = {h.section["law"].lower() for h in hits}
    problems = []

    for n in sorted(section_numbers(answer) - sent_nums):
        problems.append(f"the answer mentions section {n}, which was not sent")
    for c in citations:
        if (str(c.get("law", "")).lower(), norm_num(str(c.get("section", "")))) not in sent_pairs:
            problems.append(f"citation {c.get('law')} section {c.get('section')} was not sent")
    for law in LAWS:
        if law["name"].lower() in answer.lower() and law["name"].lower() not in sent_laws:
            problems.append(f"the answer names {law['name']}, which was not sent")
    return problems


def answer_question(question: str, search: LawSearch, province: str = "Punjab") -> Result:
    question = question.strip()
    if is_unlawful_request(question):
        return Result("refused", REFUSED)

    hits = search.search(question, province=province, k=SECTIONS_SENT)
    prompt = f"Sections found for this question:\n\n{context(hits)}\n\nQuestion: {question}"

    problems: list[str] = []
    for attempt in range(2):
        try:
            data, model = ask(PROMPT, prompt if attempt == 0 else prompt + "\n\nYour last answer cited a section that is not in the list above. Cite only the sections listed.")
        except ModelError as err:
            return Result("error", str(err), hits)
        status = data.get("status", "")
        text = (data.get("answer") or "").strip()
        cites = data.get("citations") or []
        if status == "refused":
            return Result("refused", REFUSED, hits, model=model)
        if status == "not_found":
            return Result("not_found", NOT_FOUND, hits, model=model)
        problems = verify(text, cites, hits)
        if not cites:
            problems.append("the answer has no citation")
        if not problems:
            return Result("answered", text, hits, cites, model)
    return Result("unverified", UNVERIFIED, hits, model=model, problems=problems)
