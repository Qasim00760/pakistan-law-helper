# Pakistan Law Helper

Ask a question about Pakistani law in English, Urdu or Roman Urdu. The app finds the matching sections in
11 laws and answers only from that text, naming the law, year and section for every point. If the laws it
has do not cover the question, it says so.

> Information only, not legal advice. Please meet a qualified lawyer before acting on anything here.

## What it does

- Searches 1,160 sections from 11 laws (5 federal, 6 Punjab). See [data/sources.md](data/sources.md).
- Hybrid search: meaning search (multilingual-e5-small, English + Urdu) plus exact word search (BM25),
  joined with reciprocal rank fusion. A section number in the question ("section 302") is looked up directly.
- Province menu: Punjab shows federal + Punjab laws; "Federal laws only" hides provincial laws.
- The model (Gemini, with Groq as backup) gets the top 6 sections, temperature 0.1, and must reply in JSON
  with its citations.
- Every section number and law name in the answer is checked against the sections that were sent.
  If one does not match, the answer is not shown.
- Requests for help breaking the law or making fake documents are refused politely. Questions *about*
  such offences ("what is the punishment for forgery?") are answered normally.
- The answer is written in the language of the question: English, Urdu script or Roman Urdu. Citations
  stay in English so they can be checked.
- The sections the answer used are shown beside it; other sections the search found are listed
  separately and closed, and when the laws do not cover a question they are labelled "Closest sections
  found". The disclaimer is always on screen.

## Run it

```bash
pip install -r requirements.txt
mkdir -p .streamlit
# put at least one key in .streamlit/secrets.toml (never commit this file):
#   GEMINI_API_KEY = "..."
#   GROQ_API_KEY = "..."
streamlit run app.py
```

The search model (about 130 MB) downloads from Hugging Face on first start. The search index is already
in `data/index/`.

To rebuild everything from the PDFs:

```bash
python -m utils.loader        # PDFs -> data/clean_laws/*.txt
python -m utils.chunker       # clean text -> data/sections.jsonl
python -m utils.search build  # sections -> data/index/
```

## Project layout

```
app.py                     Streamlit page
prompts/answer_prompt.txt  the instructions given to the model
utils/loader.py            PDF cleaning (drops footnotes, page numbers, repeated headers, contents pages)
utils/chunker.py           cuts each law at its section headings, with law/year/section/province/chapter
utils/search.py            embeddings, FAISS + BM25 hybrid search, province filter
utils/llm.py               Gemini / Groq calls with a JSON schema
utils/answer.py            refusal check, prompt, citation verification
tests/search_check.csv     15 questions used as the search gate
tests/questions.csv        50 questions with the correct law and section, plus 10 not covered
tests/run_eval.py          evaluation script
```

## Tests

| Test | Result |
|---|---|
| Search gate, 15 hand-written questions (incl. Urdu and Roman Urdu): correct section in top 5 | **15 / 15** |
| 50 new questions, correct section in top 5 (`python -m tests.run_eval`) | **43 / 50** (45 in top 8, 46 in top 10) |
| 50 questions, full answer with a correct citation (`python -m tests.run_eval --full`) | not run yet, needs an API key |
| 10 questions not in the files, app says it does not know | not run yet, needs an API key |

Results for each question are saved in `tests/eval_results.csv`.

## What did not work well

The search gate reached 15/15 only after I added a small Urdu/Roman Urdu glossary and a few synonyms
("security money" → advance rent, pagri) while looking at those same 15 questions, so that score is
optimistic. On 50 questions the search had not seen, it found the right section in the top 5 for 43.
The 7 misses are nearly all "near misses" in the Penal Code: the search returns the aggravated
versions of an offence (e.g. house-trespass by night, forgery of a valuable security) instead of the
basic section, because those sections repeat the same words. Cutting the PDFs was also harder than
expected: headings end with different dashes, some have no dash at all, a few numbers have typos
("19.A"), one block of the Penal Code is printed twice, and the Penal Code really has two sections
numbered 489-F. The Guardians and Wards Act PDF is a scan with no text and had to be dropped.
Finally, the security deposit example from the brief has no section of its own in the Punjab Rented
Premises Act: the law only says the tenancy agreement must state it (s. 6), so the honest answer is
that the law does not give a deadline for returning it.
