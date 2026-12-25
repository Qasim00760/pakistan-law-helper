"""Steps 6 and 7: ask the model, then check the answer before it is shown.

The check: every section number written in the answer, and every citation, must be one of the sections
that were sent to the model. A single section the search did not send means the model made it up, so the
answer is not shown. The same applies to a law name that was not sent. The one exception: a number that a sent section itself mentions may be repeated in the
explanation, but never used as a citation.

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

MESSAGES = {
    "English": {
        "not_found": "The laws in this app do not cover this question, so it cannot be answered here. Please ask a lawyer.",
        "refused": "Sorry, this app cannot help with breaking the law or making fake or forged papers. It can explain what the law says about these acts.",
        "unverified": "An answer was written, but it cited a section that the search did not find, so it is not shown. The sections found are listed on the right.",
    },
    "Roman Urdu": {
        "not_found": "Is app ke qawaneen mein is sawal ka jawab nahi hai, is liye yahan jawab nahi diya ja sakta. Barah-e-karam kisi wakeel se mashwara karein.",
        "refused": "Maazrat, ye app qanoon torne ya jaali kaghzaat banane mein madad nahi kar sakti. Ye sirf bata sakti hai ke qanoon in kaamon ke baare mein kya kehta hai.",
        "unverified": "Jawab likha gaya tha, lekin us mein aisi section ka hawala tha jo search ko nahi mili, is liye wo nahi dikhaya gaya. Jo sections mile wo daayen taraf hain.",
    },
    "Urdu": {
        "not_found": "اس ایپ میں موجود قوانین اس سوال کا جواب نہیں دیتے، اس لیے یہاں جواب نہیں دیا جا سکتا۔ براہ کرم کسی وکیل سے مشورہ کریں۔",
        "refused": "معذرت، یہ ایپ قانون توڑنے یا جعلی کاغذات بنانے میں مدد نہیں کر سکتی۔ یہ صرف یہ بتا سکتی ہے کہ قانون ان کاموں کے بارے میں کیا کہتا ہے۔",
        "unverified": "جواب لکھا گیا تھا، لیکن اس میں ایسی دفعہ کا حوالہ تھا جو تلاش میں نہیں ملی، اس لیے وہ نہیں دکھایا گیا۔ ملنے والی دفعات دائیں طرف ہیں۔",
    },
}
NOT_FOUND = MESSAGES["English"]["not_found"]
REFUSED = MESSAGES["English"]["refused"]
UNVERIFIED = MESSAGES["English"]["unverified"]

URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")
ROMAN_URDU_WORDS = {
    "hai", "hain", "ka", "ki", "ke", "ko", "kya", "kia", "kaise", "kese", "kab", "kyun", "mera", "meri", "mere",
    "mujhe", "mujy", "nahi", "nahin", "se", "mein", "main", "agar", "aur", "ya", "wala", "kar", "karna",
    "sakta", "sakti", "sakte", "raha", "rahi", "diya", "liya", "ghar", "saza", "qanoon", "kiraydar", "malik",
    "jaali", "jali", "banaye", "banayen", "banana", "chahiye", "karun", "karein", "wapas", "paise", "tankhwah",
    "shadi", "biwi", "shohar", "talaq", "kiraya", "makaan", "dukan", "kaisay", "kahan", "kitni", "kitna",
}


def language(question: str) -> str:
    """English, Urdu (Urdu script) or Roman Urdu, so the answer can be written the same way."""
    if URDU_SCRIPT.search(question):
        return "Urdu"
    words = re.findall(r"[a-z]+", question.lower())
    if words and sum(w in ROMAN_URDU_WORDS for w in words) >= max(2, len(words) // 4):
        return "Roman Urdu"
    return "English"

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
# Urdu script: "جعلی رجسٹری کیسے بنائیں"
UNLAWFUL_REQUEST_URDU = re.compile(r"(جعلی|نقلی|رشوت)[^؟?.!]{0,60}?(کیسے|کیسا|طریقہ|بنا|دوں|دیں)")
# "section 6", "sections 6, 12 and 19", "s. 302", "section 17-A(1)"
SECTION_IN_TEXT = re.compile(r"\b(?:sections?|secs?\.?|s\.)\s+((?:\d{1,3}(?:-?[A-Z]{1,2})?(?:\([^)]{1,6}\))*(?:\s*(?:,|and|or|to|&)\s*)?)+)", re.I)
NUMBER = re.compile(r"\d{1,3}(?:-?[A-Z]{1,2})?(?![A-Za-z\d])")
# A formal citation: "(Pakistan Penal Code 1860, section 379)"
CITATION = re.compile(r"\([^()]*\b\d{4},\s*(?:sections?|s\.)\s[^()]*(?:\([^()]*\)[^()]*)*\)", re.I)
SUBSECTION = re.compile(r"\([^)]{1,6}\)")


@dataclass
class Result:
    status: str  # answered, not_found, refused, unverified, error
    answer: str
    hits: list[Hit] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    model: str = ""
    problems: list[str] = field(default_factory=list)
    language: str = "English"


def is_unlawful_request(question: str) -> bool:
    return bool(UNLAWFUL_REQUEST.search(question) or UNLAWFUL_REQUEST_UR.search(question) or UNLAWFUL_REQUEST_URDU.search(question))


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

    # A sent section may itself name others ("contravenes section 5 or sections 7 to 13"). Repeating that in
    # the explanation is faithful to the law; using such a section as a citation is not allowed.
    named_in_sent = set().union(*(section_numbers(f"{h.section['heading']} {h.section['text']}") for h in hits))
    cited = set().union(*(section_numbers(c) for c in CITATION.findall(answer)))
    mentioned = section_numbers(CITATION.sub(" ", answer))
    for n in sorted((cited - sent_nums) | (mentioned - sent_nums - named_in_sent)):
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
    lang = language(question)
    msg = MESSAGES[lang]
    if is_unlawful_request(question):
        return Result("refused", msg["refused"], language=lang)

    hits = search.with_referenced(search.search(question, province=province, k=SECTIONS_SENT))
    prompt = (
        f"Sections found for this question:\n\n{context(hits)}\n\nQuestion: {question}\n\n"
        f"Write the answer in {lang}."
    )

    problems: list[str] = []
    for attempt in range(2):
        try:
            data, model = ask(PROMPT, prompt if attempt == 0 else prompt + "\n\nYour last answer cited a section that is not in the list above. Cite only the sections listed.")
        except ModelError as err:
            return Result("error", str(err), hits, language=lang)
        status = data.get("status", "")
        text = (data.get("answer") or "").strip()
        cites = data.get("citations") or []
        if status == "refused":
            return Result("refused", msg["refused"], hits, model=model, language=lang)
        if status == "not_found":
            return Result("not_found", msg["not_found"], hits, model=model, language=lang)
        problems = verify(text, cites, hits)
        if not cites:
            problems.append("the answer has no citation")
        if not problems:
            return Result("answered", text, hits, cites, model, language=lang)
    return Result("unverified", msg["unverified"], hits, model=model, problems=problems, language=lang)
