"""The citation check and the referenced sections. No model or API key needed: python -m pytest tests"""

from utils.answer import verify
from utils.search import Hit, LawSearch, load_sections

SECTIONS = {s["id"]: s for s in load_sections()}


def hits(*ids):
    return [Hit(SECTIONS[i], 1.0, "") for i in ids]


def cite(section, law="Payment of Wages Act"):
    return [{"law": law, "year": 1936, "section": section}]


WAGES = hits("payment_of_wages_act_1936:20")


def test_number_named_inside_a_sent_section_may_be_repeated():
    text = "An employer who breaks section 5 or sections 7 to 13 can be fined (Payment of Wages Act 1936, section 20(1))."
    assert verify(text, cite("20"), WAGES) == []


def test_that_number_may_not_be_used_as_a_citation():
    assert verify("Wages are due on time (Payment of Wages Act 1936, section 5).", cite("20"), WAGES)
    assert verify("Wages are due on time.", cite("5"), WAGES)


def test_invented_number_is_caught():
    assert verify("See section 99 (Payment of Wages Act 1936, section 20).", cite("20"), WAGES)


def test_sections_named_in_a_heading_are_added():
    search = LawSearch(embedder=object())
    found = [h.section["id"] for h in search.with_referenced(hits("ppc_1860:165-A"))]
    assert found == ["ppc_1860:165-A", "ppc_1860:161", "ppc_1860:165"]
