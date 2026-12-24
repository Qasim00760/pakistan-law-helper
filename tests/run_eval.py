"""Evaluation on tests/questions.csv (50 in-scope questions with the correct law and section written by
hand, plus 10 questions the laws in this app do not cover).

Run:
  python -m tests.run_eval            # search only: is a correct section in the top 5? (no API key needed)
  python -m tests.run_eval --holdout  # search only, on tests/holdout.csv (40 questions written before the search was tuned)
  python -m tests.run_eval --full     # full answers: needs GEMINI_API_KEY or GROQ_API_KEY in the environment

Full mode counts an in-scope question as correct when the app answers AND cites at least one of the
expected sections, and an out-of-scope question as correct when the app says it does not know.
Results are written to tests/eval_results.csv.
"""

import csv
import sys
import time
from pathlib import Path

from utils.search import LawSearch

HERE = Path(__file__).parent
CASES = HERE / "questions.csv"
OUT = HERE / "eval_results.csv"


def base(section_id: str) -> str:
    return section_id.split("#")[0]


def cited_ids(result, hits) -> set[str]:
    """Map the model's (law, section) citations back to section ids among the sections it was sent."""
    ids = set()
    for c in result.citations or []:
        for h in hits:
            s = h.section
            if str(c.get("section", "")).replace(" ", "").upper() == s["section"].upper() and str(c.get("year")) == str(s["year"]):
                ids.add(s["id"])
    return ids


def main(full: bool, holdout: bool = False) -> None:
    search = LawSearch()
    cases, results = (HERE / "holdout.csv", HERE / "holdout_results.csv") if holdout else (CASES, OUT)
    rows = list(csv.DictReader(cases.open(encoding="utf-8")))
    if full:
        from utils.answer import answer_question

    out, search_ok, answer_ok, in_scope, out_scope_ok, out_scope = [], 0, 0, 0, 0, 0
    for row in rows:
        expected = set(row["expected"].split(";"))
        none = row["expected"] == "NONE"
        hits = search.search(row["question"], province="Punjab", k=5)
        got = [h.section["id"] for h in hits]
        rank = None if none else next((i + 1 for i, g in enumerate(got) if g in expected), None)
        record = {"id": row["id"], "question": row["question"], "expected": row["expected"],
                  "search_rank": rank or "", "top5": " ".join(got)}
        if not none:
            in_scope += 1
            search_ok += rank is not None
        else:
            out_scope += 1

        if full:
            result = answer_question(row["question"], search, province="Punjab")
            record["status"] = result.status
            record["model"] = result.model or ""
            if none:
                good = result.status == "not_found"
                out_scope_ok += good
            else:
                cited = cited_ids(result, result.hits)
                record["cited"] = " ".join(sorted(cited))
                good = result.status == "answered" and bool(cited & expected)
                answer_ok += good
            record["correct"] = "yes" if good else "no"
            print(f"{'OK ' if good else 'BAD'} {row['id']:>2} {result.status:<11} {row['question'][:70]}")
            time.sleep(1)  # stay under free-tier rate limits
        elif not none:
            print(f"{('top ' + str(rank)) if rank else 'MISSED':<7} {row['id']:>2} {row['question'][:70]}")
        out.append(record)

    fields = ["id", "question", "expected", "search_rank", "top5", "status", "model", "cited", "correct"]
    with results.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    print(f"\nSearch: {search_ok}/{in_scope} in-scope questions have a correct section in the top 5")
    if full:
        print(f"Answers: {answer_ok}/{in_scope} in-scope questions answered with a correct citation")
        print(f"Not in files: {out_scope_ok}/{out_scope} correctly answered 'I don't know'")
    print(f"Details: {results}")


if __name__ == "__main__":
    main(full="--full" in sys.argv, holdout="--holdout" in sys.argv)
