"""Step 5 gate: the correct section must be in the top 5 for every hand-written question before the
model is used at all.

Run:  python -m tests.check_search
"""

import csv
from pathlib import Path

from utils.search import LawSearch

CASES = Path(__file__).with_name("search_check.csv")


def main():
    search = LawSearch()
    passed = 0
    rows = list(csv.DictReader(CASES.open(encoding="utf-8")))
    for row in rows:
        expected = set(row["expected"].split(";"))
        hits = search.search(row["question"], province="Punjab", k=5)
        got = [h.section["id"] for h in hits]
        rank = next((i + 1 for i, g in enumerate(got) if g in expected), None)
        passed += rank is not None
        mark = f"top {rank}" if rank else "MISSED"
        print(f"{mark:<7} {row['question'][:60]:<60} got: {', '.join(g.split(':')[0][:12] + ' s.' + g.split(':')[1] for g in got)}")
    print(f"\n{passed}/{len(rows)} questions have a correct section in the top 5")
    return passed == len(rows)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
