"""Pakistan Law Helper: answers questions only from the law sections it finds, with the law, year and
section for every point, and says so when the answer is not in its laws.

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from utils.answer import answer_question
from utils.search import LawSearch

ROOT = Path(__file__).resolve().parent
LAWS = json.loads((ROOT / "data" / "laws.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Pakistan Law Helper", page_icon="⚖️", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Caslon+Text:wght@400;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stSelectbox { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3, .law-title { font-family: 'Libre Caslon Text', serif !important; color: #0f3d2e; }
[data-testid="stMainBlockContainer"] { padding-top: 1.6rem; max-width: 1180px; }
.disclaimer { background: #fbf4e4; border-left: 4px solid #b8892b; padding: 10px 14px; border-radius: 4px;
              color: #4a3b16; font-size: 0.92rem; margin: 4px 0 18px; }
.answer { background: #ffffff; border: 1px solid #d9e3dd; border-top: 4px solid #0f3d2e; border-radius: 6px;
          padding: 18px 20px; line-height: 1.7; font-size: 1.02rem; }
.answer.warn { border-top-color: #b8892b; }
.answer.stop { border-top-color: #9b2c2c; }
.cite-list { margin: 12px 0 0; padding: 0; list-style: none; }
.cite-list li { display: inline-block; background: #eef3f0; color: #0f3d2e; border-radius: 999px;
                padding: 3px 10px; margin: 0 6px 6px 0; font-size: 0.83rem; font-weight: 500; }
.meta { color: #5d6b64; font-size: 0.8rem; margin-top: 10px; }
.sec-head { font-weight: 600; color: #0f3d2e; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the law library (first start downloads the search model)...")
def get_search() -> LawSearch:
    return LawSearch()


EXAMPLES = {
    "Security deposit": "My landlord is not returning my security money",
    "Theft": "What is the punishment for theft?",
    "Second marriage": "Can a husband marry again without his first wife's permission?",
    "Late salary": "My employer is late in paying my salary",
    "Kiraydar": "kiraydar ko ghar se kab nikala ja sakta hai",
}

st.title("Pakistan Law Helper")
st.markdown(
    '<div class="disclaimer"><b>Information only, not legal advice.</b> This app quotes the law text it has; it '
    "does not know the facts of your case. Please meet a qualified lawyer before you act on anything here.</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    province = st.selectbox(
        "Province",
        ["Punjab", "Federal laws only"],
        help="Federal laws apply everywhere. Punjab also includes Punjab's own laws. Laws of different provinces are never mixed in one answer.",
    )
    province_key = "Federal" if province == "Federal laws only" else province
    st.subheader("Laws in this app")
    for law in LAWS:
        if province_key == "Federal" and law["province"] != "Federal":
            continue
        st.markdown(f"- [{law['name']} {law['year']}]({law['source']}) · {law['province']}")
    st.caption("Text taken from the Punjab Code, Government of the Punjab (punjabcode.punjab.gov.pk).")

search = get_search()  # load the search model and index before the first question, not during it

left, right = st.columns([3, 2], gap="large")

with left:
    if "question" not in st.session_state:
        st.session_state.question = ""
    st.caption("Try an example")
    picked = st.pills("Examples", list(EXAMPLES), label_visibility="collapsed", key="example")
    if picked and st.session_state.get("last_example") != picked:
        st.session_state.last_example = picked
        st.session_state.question = EXAMPLES[picked]
        st.session_state.pop("result", None)  # the old answer belongs to the old question
    with st.form("ask"):
        question = st.text_area(
            "Your question",
            key="question",
            placeholder="For example: My landlord wants me to leave before the agreement ends. What does the law say?",
            height=110,
        )
        asked = st.form_submit_button("Find the law", type="primary")

    result = None
    if asked and len(question.strip()) >= 5:
        with st.spinner("Searching the laws and checking the answer..."):
            result = answer_question(question, search, province_key)
        st.session_state.result = result
    elif asked:
        st.warning("Please type a question of at least a few words.")
    result = st.session_state.get("result")

    if result:
        cls = {"answered": "", "not_found": "warn", "unverified": "warn", "refused": "stop", "error": "stop"}[result.status]
        title = {
            "answered": "What the law says",
            "not_found": "Not in these laws",
            "unverified": "Answer withheld",
            "refused": "Cannot help with this",
            "error": "Something went wrong",
        }[result.status]
        body = html.escape(result.answer).replace("\n", "<br>")
        cites = ""
        if result.citations:
            cites = '<ul class="cite-list">' + "".join(
                f"<li>{html.escape(str(c['law']))} {c['year']}, s. {html.escape(str(c['section']))}</li>" for c in result.citations
            ) + "</ul>"
        meta = f'<div class="meta">Answered by {html.escape(result.model)} from the sections on the right.</div>' if result.model and result.status == "answered" else ""
        st.subheader(title)
        st.markdown(f'<div class="answer {cls}">{body}{cites}{meta}</div>', unsafe_allow_html=True)

with right:
    st.subheader("Law text used")
    result = st.session_state.get("result")
    if not result or not result.hits:
        st.caption("The exact words of the sections the search finds will show here.")
    else:
        cited = {(str(c["law"]).lower(), str(c["section"]).replace("-", "").upper()) for c in (result.citations or [])}
        for h in result.hits:
            s = h.section
            is_cited = (s["law"].lower(), s["section"].replace("-", "").upper()) in cited
            label = f"{'✓ ' if is_cited else ''}{s['law']} {s['year']}, section {s['section']}: {s['heading']}"
            with st.expander(label, expanded=is_cited):
                st.markdown(f"<span class='sec-head'>{html.escape(s['heading'])}</span>", unsafe_allow_html=True)
                st.write(s["text"])
                st.caption(f"{s['province']} · [source]({s['source']})")
