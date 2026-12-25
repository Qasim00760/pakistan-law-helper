# Pakistan Law Helper

Ask a question about Pakistani law in English, Urdu or Roman Urdu. The app finds the matching sections in
11 laws and answers only from that text, naming the law, year and section for every point. If the laws it
has do not cover the question, it says so.

> Information only, not legal advice. Please meet a qualified lawyer before acting on anything here.

## What it does

- Searches 1,160 sections from 11 laws (5 federal, 6 Punjab). See [data/sources.md](data/sources.md).
- Hybrid search: meaning search (multilingual-e5-small, English + Urdu) plus exact word search (BM25),
  joined with reciprocal rank fusion. Each section also has 4 everyday-language questions written once by
  Gemini from its text ("Is it a crime for a government official to take money to do their job?"), so "bribe"
  finds "gratification other than legal remuneration". They are used for searching only. A section number in the question ("section 302") is looked up directly.
- Province menu: Punjab shows federal + Punjab laws; "Federal laws only" hides provincial laws.
- The model (Gemini 3.5 Flash-Lite, with Groq as backup; set `GEMINI_MODEL` to use another one) gets the top 6 sections, temperature 0.1, and must reply in JSON
  with its citations.
- Every section number and law name in the answer is checked against the sections that were sent.
  If one does not match, the answer is not shown.
- A section whose heading refers to others ("offences defined in Sections 161 and 165") brings those along.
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
python -m utils.plain_questions  # sections -> data/plain_questions.json (needs GEMINI_API_KEY)
python -m utils.search build  # sections -> data/index/
```

## Project layout

```
app.py                     Streamlit page
prompts/answer_prompt.txt  the instructions given to the model
utils/loader.py            PDF cleaning (drops footnotes, page numbers, repeated headers, contents pages)
utils/chunker.py           cuts each law at its section headings, with law/year/section/province/chapter
utils/search.py            embeddings, FAISS + BM25 hybrid search, province filter
utils/plain_questions.py   writes the everyday questions for each section (run once)
utils/llm.py               Gemini / Groq calls with a JSON schema
utils/answer.py            refusal check, prompt, citation verification
tests/search_check.csv     15 questions used as the search gate
tests/questions.csv        50 questions with the correct law and section, plus 10 not covered
tests/holdout.csv          70 more questions for the search
tests/run_eval.py          evaluation script
```

## Tests

| Test | Result |
|---|---|
| Search gate, 15 hand-written questions (incl. Urdu and Roman Urdu): correct section in top 5 | **15 / 15** |
| 50 labelled questions, correct section in top 5 (`python -m tests.run_eval`) | **49 / 50** (was 43) |
| 40 more questions, also used to choose the search weights (`--holdout`, rows h01-h40) | **40 / 40** (was 32) |
| 30 questions never used to choose settings (`--holdout`, rows j01-j30) | **28 / 30** (was 16) |
| 50 questions, full answer with a correct citation (`python -m tests.run_eval --full`) | not run yet, needs an API key |
| 10 questions not in the files, app says it does not know | not run yet, needs an API key |

The last row is the fair one. The search tests run on GitHub Actions for every change to the search. Results for
each question are in `tests/eval_results.csv` and `tests/holdout_results.csv`.

## What did not work well

The first search found the right section for 43 of the 50 labelled questions, but only 16 of 30 newer, more
everyday ones. A hand-written list of everyday words fixed all 50 and still found only 14 of those 30: it had
learned the test, not the problem. Four plain questions per section, written by a model that saw only the section,
replaced that list. Still missed: "What is the punishment for abortion?" (the law says isqat-i-haml) and basic
forgery, where the law repeats the same words in many sections. The small Urdu/Roman Urdu glossary was written
while looking at the 15 gate questions, so that score is optimistic. Cutting the PDFs was also harder than
expected: headings end with different dashes, some have no dash at all, a few numbers have typos
("19.A"), one block of the Penal Code is printed twice, and the Penal Code really has two sections
numbered 489-F. The Guardians and Wards Act PDF is a scan with no text and had to be dropped.
Finally, the security deposit example from the brief has no section of its own in the Punjab Rented
Premises Act: the law only says the tenancy agreement must state it (s. 6), so the honest answer is
that the law does not give a deadline for returning it.
