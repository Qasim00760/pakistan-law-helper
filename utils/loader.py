"""Step 2: pull clean text out of the law PDFs.

What gets removed:
- footnotes and the small reference numbers that point to them (they are set in a smaller font,
  so every character under BODY_MIN_SIZE is dropped);
- lines that repeat on many pages (running headers and footers);
- lines that are only a page number;
- the table of contents at the start of each PDF (the law text starts at section 1).

Run:  python -m utils.loader      -> writes data/clean_laws/<law id>.txt
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_laws"
CLEAN = ROOT / "data" / "clean_laws"
LAWS = json.loads((ROOT / "data" / "laws.json").read_text(encoding="utf-8"))

BODY_MIN_SIZE = 10  # body text is 11-13 pt; footnotes are 8 pt and footnote markers 5-6.5 pt
REPEAT_SHARE = 0.4  # a line found on 40% or more of the pages is a header or footer

# A section heading such as "17. Rent Registrar.– ..." or "295-A. Deliberate ...–". The heading ends with a
# full stop followed by a dash (the PDFs use -, – or —). Contents pages list the same headings without the dash.
SECTION_ONE = re.compile(r"(?m)^\s*\[?1\s*\.\s+[A-Z][^\n]{0,200}?(?:\n[^\n]{0,200}?)?\.\s*[–—-]")


def page_lines(pdf_path: Path) -> list[list[str]]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            body = page.filter(lambda o: o.get("object_type") != "char" or o.get("size", 0) >= BODY_MIN_SIZE)
            text = body.extract_text() or ""
            pages.append([ln.rstrip() for ln in text.splitlines()])
    return pages


def norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_law(pdf_path: Path) -> str:
    pages = page_lines(pdf_path)
    counts = Counter(n for lines in pages for n in {norm(ln) for ln in lines if ln.strip()})
    limit = max(3, int(len(pages) * REPEAT_SHARE))
    repeated = {n for n, c in counts.items() if c >= limit}

    kept = []
    for lines in pages:
        for ln in lines:
            s = ln.strip()
            if not s or norm(s) in repeated:
                continue
            if re.fullmatch(r"(page\s*)?\d{1,4}(\s*of\s*\d+)?", s, re.I):
                continue
            kept.append(s)
    text = "\n".join(kept)
    text = text.replace(" ", " ").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[ \t]+", " ", text)

    # Drop the table of contents: the law text begins at section 1 written with its dash.
    first = SECTION_ONE.search(text)
    if first:
        # keep the law's title lines just above section 1 (long title / preamble), up to 1500 characters back
        head = text[: first.start()]
        cut = head.rfind("\nTEXT\n")
        start = cut + 6 if cut != -1 else max(0, first.start() - 1500)
        text = text[start:]
    return text.strip() + "\n"


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    for law in LAWS:
        text = clean_law(RAW / law["file"])
        (CLEAN / f"{law['id']}.txt").write_text(text, encoding="utf-8")
        print(f"{law['id']:<40} {len(text):>8} characters")


if __name__ == "__main__":
    main()
