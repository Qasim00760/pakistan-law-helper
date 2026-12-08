"""Step 3: cut each clean law into whole sections.

A section starts at a line like "302. Punishment of qatl-i-amd.– ..." (number, full stop, heading, full stop,
dash). The heading can run over two or three lines. A number at the start of a line only counts as a new
section when it is followed by such a heading AND it comes after the previous section in order, so numbered
items inside a section ("2. ...") are never mistaken for sections. Text is never cut after a fixed number of
words: every piece is one complete section.

Every piece keeps: law id and name, year, province, section number, heading and chapter.

Run:  python -m utils.chunker      -> writes data/sections.jsonl
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean_laws"
OUT = ROOT / "data" / "sections.jsonl"
LAWS = json.loads((ROOT / "data" / "laws.json").read_text(encoding="utf-8"))

# "[295-A." / "302." / "17 ." at the start of a line, followed by a capital letter or a quote.
START = re.compile(r"(?m)^\[{0,2}(\d{1,3}(?:-?[A-Z]{1,3})?)\s*\.\s*(?=[A-Z\"'\[(])")
# The heading ends at the first "full stop + dash" (or colon + dash) within the next few lines.
HEADING_END = re.compile(r"[.:;]\s*\]?\s*[–—-]+")
# Some headings in the source PDFs lost their dash ("27. Agreement in restraint of trade void. Saving of ...").
NO_DASH_HEADING = re.compile(r"([^\n]{3,150}?)\.\s+(?=[A-Z(\"'])")
CHAPTER = re.compile(r"(?m)^(?:CHAPTER|PART)\s+[IVXLC\d]+[A-Z-]*\b.*$")
REPEALED = re.compile(r"[\[\]\s*.,;]*(?:Rep(?:ealed)?\.?[^\]]{0,60}\]?|Omitted[^\]]{0,60}\]?)?[\[\]\s*.,;]*", re.I)
SCHEDULE = re.compile(r"(?m)^\s*(?:THE\s+)?(?:FIRST\s+|SECOND\s+)?SCHEDULE\b")


@dataclass
class Section:
    id: str
    law_id: str
    law: str
    year: int
    province: str
    section: str
    heading: str
    chapter: str
    text: str
    source: str


def number_key(num: str) -> tuple[int, str]:
    m = re.match(r"(\d+)-?([A-Z]*)", num)
    return int(m.group(1)), m.group(2)


def find_headings(text: str) -> list[tuple[int, str, str, int]]:
    """Return (start, section number, heading, body start) for every real section heading, in order."""
    found = []
    last = (0, "")
    for m in START.finditer(text):
        num = m.group(1).replace(" ", "")
        key = number_key(num)
        # Sections only move forward; allow gaps (repealed sections) but not jumps back.
        # The PPC really has two sections numbered 489-F (prize bonds, then cheques); a repeated number is kept
        # only when it carries its own dash heading.
        repeat = key == last and found and num == found[-1][1]
        if (key <= last and not repeat) or key[0] > last[0] + 60:
            continue
        window = text[m.end() : m.end() + 320]
        end = HEADING_END.search(window)
        if repeat and (not end or " ".join(window[: end.start()].split()).lower().strip(" ,[]") == found[-1][2].lower()):
            continue  # same number with the same heading: a block printed twice in the source PDF
        if end and (end.start() > 260 or window[: end.start()].count("\n") > 2 or re.search(r"\.\s+[A-Z]", window[: end.start()])):
            end = None  # the dash belongs to something later in the text, not to this heading
        if not end:
            # Only accept a dash-less heading for the very next section number, so numbered list items
            # inside a section are not taken for sections.
            # (a small gap is allowed: omitted sections often leave no line behind at all)
            # Lines starting with "[" were rewritten by an amendment; a block like "[86 to 90. * * *]" can sit before them.
            gap = 8 if m.group(0).startswith("[") else 4
            is_next = last[0] < key[0] <= last[0] + gap or (key[0] == last[0] and key[1] > last[1])
            nd = NO_DASH_HEADING.match(window) if is_next else None
            if not nd:
                continue
            end = nd
            heading = nd.group(1)
            found.append((m.start(), num, " ".join(heading.split()).strip(" ,[]"), m.end() + nd.end()))
            last = key
            continue
        heading = window[: end.start()]
        found.append((m.start(), num, " ".join(heading.split()).strip(" ,[]"), m.end() + end.end()))
        last = key
    return found


def split_law(law: dict) -> list[Section]:
    text = (CLEAN / f"{law['id']}.txt").read_text(encoding="utf-8")
    sched = SCHEDULE.search(text, pos=len(text) // 2)  # schedules sit at the end; ignore them
    if sched:
        text = text[: sched.start()]

    # One source typo writes "19.A Power to ..." for section 19A; normalise "<n>.<Letter> " to "<n><Letter>. ".
    text = re.sub(r"(?m)^(\[{0,2}\d{1,3})\.([A-Z])\s", r"\1\2. ", text)
    heads = find_headings(text)
    sections = []
    chapter = ""
    seen_ids: dict[str, int] = {}
    for i, (start, num, heading, body_start) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        body = text[body_start:end]
        # A chapter heading between two sections belongs to the next section, not to the end of this one.
        next_chapter = None
        cm = list(CHAPTER.finditer(body))
        if cm:
            tail = body[cm[-1].start() :]
            title_lines = [ln for ln in tail.splitlines()[1:4] if ln.isupper()]
            next_chapter = " ".join([cm[-1].group(0).strip(), *title_lines]).strip()
            body = body[: cm[-1].start()]
        body = " ".join(body.split())
        if REPEALED.fullmatch(body):
            continue  # repealed or omitted: no law text left to answer from
        sid = f"{law['id']}:{num}"
        seen_ids[sid] = seen_ids.get(sid, 0) + 1
        if seen_ids[sid] > 1:
            sid += f"#{seen_ids[sid]}"
        sections.append(
            Section(
                id=sid,
                law_id=law["id"],
                law=law["name"],
                year=law["year"],
                province=law["province"],
                section=num,
                heading=heading,
                chapter=chapter,
                text=body,
                source=law["source"],
            )
        )
        if next_chapter:
            chapter = next_chapter
    return sections


def main():
    total = 0
    with OUT.open("w", encoding="utf-8") as f:
        for law in LAWS:
            secs = split_law(law)
            total += len(secs)
            for s in secs:
                f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            nums = [s.section for s in secs]
            print(f"{law['id']:<40} {len(secs):>4} sections  first={nums[:3]} last={nums[-3:]}")
    print("total sections:", total)


if __name__ == "__main__":
    main()
