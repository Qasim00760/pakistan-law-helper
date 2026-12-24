"""Steps 4 and 5: turn sections into numbers and search them two ways.

- Meaning search: multilingual-e5-small (understands English and Urdu), run with ONNX Runtime so no
  GPU or PyTorch is needed. Vectors are saved to data/index/ so they are built once, not on every start.
- Word search: BM25 over the law name, heading and text, for exact words and legal terms.
- Section numbers: "section 15", "s. 302", "دفعہ 489" or "PPC 420" in a question pulls that exact
  section to the top.

The two rankings are joined with reciprocal rank fusion. Only laws for the chosen province (plus federal
laws, which apply everywhere) are searched, so one province's law is never mixed with another's.

Build the index:  python -m utils.search build
Try a question:   python -m utils.search "landlord not returning security"
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import snowballstemmer

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = ROOT / "data" / "sections.jsonl"
INDEX_DIR = ROOT / "data" / "index"
PLAIN_QUESTIONS = ROOT / "data" / "plain_questions.json"
MODEL_DIR = ROOT / "models" / "multilingual-e5-small"
HF_REPO = "Xenova/multilingual-e5-small"
MODEL_FILES = {"tokenizer.json": "tokenizer.json", "model.onnx": "onnx/model_quantized.onnx"}
MAX_TOKENS = 512
RRF_K = 60
TITLE_WEIGHT = 0.8  # heading match, a little less than the three full rankings

# Short names people use for the laws, so "PPC 420" or "rent act section 15" finds the right law.
LAW_ALIASES = {
    "ppc_1860": ["ppc", "penal code", "pakistan penal code", "تعزیرات پاکستان"],
    "contract_act_1872": ["contract act"],
    "specific_relief_act_1877": ["specific relief"],
    "transfer_of_property_act_1882": ["transfer of property", "tpa"],
    "muslim_family_laws_ordinance_1961": ["muslim family laws", "mflo", "family laws ordinance"],
    "payment_of_wages_act_1936": ["payment of wages", "wages act"],
    "family_courts_act_1964": ["family courts act", "family court act"],
    "punjab_consumer_protection_act_2005": ["consumer protection"],
    "punjab_rented_premises_act_2009": ["rented premises", "rent act"],
    "harassment_at_workplace_act_2010": ["harassment", "workplace act"],
    "punjab_women_violence_act_2016": ["protection of women against violence", "women against violence"],
}
# Common Urdu and Roman Urdu words for legal matters, added to the question in English so both searches can
# match the English law text. Only adds words; the original question is kept.
GLOSSARY = {
    "kiraydar": "tenant", "kirayedar": "tenant", "kiraya": "rent", "kiraye": "rent", "makan malik": "landlord",
    "malik makan": "landlord", "nikala": "eviction evict", "nikalna": "eviction evict", "bedakhli": "eviction",
    "zamanat": "security deposit", "chori": "theft", "saza": "punishment", "dhoka": "cheating", "dhoke": "cheating",
    "qatl": "qatl murder", "talaq": "talaq divorce", "khula": "khula dissolution of marriage", "nikah": "marriage nikah",
    "doosri shadi": "polygamy second marriage", "dusri shadi": "polygamy second marriage", "shadi": "marriage",
    "nan nafqa": "maintenance", "nafqa": "maintenance", "kharcha": "maintenance", "haq mehr": "dower",
    "tankhwah": "wages salary payment", "tankha": "wages salary payment", "mulazmat": "employment employer",
    "harassment": "harassment", "hirasani": "harassment", "tashaddud": "violence", "maar peet": "violence hurt",
    "khareedari": "purchase consumer", "kharab cheez": "defective product", "jaidad": "property", "hiba": "gift",
    "muahida": "agreement contract", "muahide": "agreement contract", "bachay": "child guardian",
    # English everyday words for the terms the laws use
    "security money": "security advance rent pagri", "security deposit": "security advance rent pagri",
    "deposit": "security advance rent", "advance": "advance rent security",
    # Urdu script
    "کرایہ دار": "tenant", "کرایہ": "rent", "مالک مکان": "landlord", "بے دخلی": "eviction", "چوری": "theft",
    "سزا": "punishment", "دھوکہ": "cheating", "دھوکا": "cheating", "قتل": "qatl murder", "طلاق": "talaq divorce",
    "خلع": "khula dissolution of marriage", "نکاح": "marriage", "دوسری شادی": "polygamy second marriage",
    "نان نفقہ": "maintenance", "حق مہر": "dower", "تنخواہ": "wages salary", "ہراسانی": "harassment",
    "تشدد": "violence", "جائیداد": "property", "ہبہ": "gift", "معاہدہ": "agreement contract",
}

# Everyday English for things the laws call by another name. Matched as whole words; "*" stands for any ending.
LEGAL_TERMS = {
    "threat* to kill|threat* me|death threat*|threat* to harm|threat* to hurt": "criminal intimidation",
    "blackmail*|forced me to pay|forced to pay|demand* money|bhatta": "extortion",
    "bribe*|bribery": "public servant taking gratification",
    "steal*|stole|robbed my": "theft",
    "stolen": "stolen property",
    "forged|fake document*|fake signature*|fake paper*": "forgery",
    "fake currency|fake note*|fake money|counterfeit money": "counterfeit currency-notes",
    "cheated|scam*|fraudster*|conned": "cheating dishonestly inducing delivery of property",
    "pretend* to be": "cheating by personation",
    "locked me|locked up|not let me leave|kept me in": "wrongful confinement",
    "beat me|beaten|slapped|punched|hit me": "hurt assault criminal force",
    "try* to kill|tried to kill|attempt* murder": "attempt to commit qatl-i-amd",
    "murder*": "qatl-i-amd",
    "accident|careless driving|rash driving": "rash or negligent driving",
    "damaged my|broke my|vandal*": "mischief",
    "broke into|entered my house": "house-trespass",
    "false rumour*|ruin* my reputation": "defamation",
    "break* a contract|break* the contract|broke the contract|breaks contract|breach of contract|breaks the agreement|broke the agreement":
        "compensation for loss caused by breach of contract",
    "forced to sign|signed under threat|under pressure": "coercion undue influence free consent",
    "minor|underage|under 18": "competent to contract age of majority",
    "security money|security deposit|advance rent|pagri": "contents of tenancy agreement",
    "guarantor*": "surety liability",
    "offer*": "proposal",
    "withdraw*|take back": "revocation",
    "force the seller|enforce a contract|specific performance": "specific performance enforceable",
    "salary|pay slip": "wages",
    "salary cut|cut my salary|cut my wages": "deductions from wages",
    "fired|sacked": "terminated employment wages",
    "second wife|marry again|another wife": "polygamy",
    "what cases|which cases|which matters|what matters": "jurisdiction",
    "throw* me out|kick* me out|thrown out": "eviction right to reside in house",
    "repair*": "maintain premises obligations",
    "refund*|return the product|exchange the product": "return and refund policy",
    "bill|invoice": "receipt",
    "faulty|broken product|bad product": "defective product",
}
_TERM_PATTERNS = [
    (re.compile(r"\b(?:" + "|".join(re.escape(t).replace(r"\*", r"\w*") for t in terms.split("|")) + r")\b"), legal)
    for terms, legal in LEGAL_TERMS.items()
]


def legal_terms(question: str) -> list[str]:
    q = question.lower()
    found = [en for term, en in GLOSSARY.items() if term in q]
    found += [legal for pattern, legal in _TERM_PATTERNS if pattern.search(q)]
    return list(dict.fromkeys(found))


def expand(question: str) -> str:
    extra = legal_terms(question)
    return question + (" (" + " ".join(extra) + ")" if extra else "")


SECTION_REF = re.compile(r"(?:\bsection|\bsec\.?|\bs\.|دفعہ|دفعه)\s*(\d{1,3}(?:-?[A-Za-z]{1,2})?)\b|\b(\d{1,3}(?:-?[A-Z])?)\s*(?:ppc|PPC)\b", re.I)


@dataclass
class Hit:
    section: dict
    score: float
    why: str


def load_sections() -> list[dict]:
    return [json.loads(line) for line in SECTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_num(n: str) -> str:
    return n.replace("-", "").upper()


# ---------------------------------------------------------------- embeddings

class Embedder:
    """multilingual-e5-small via ONNX Runtime. e5 expects "query: " and "passage: " prefixes."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        paths = {k: model_dir / k for k in MODEL_FILES}
        if not all(p.exists() for p in paths.values()):
            paths = self._download(model_dir)
        self.tok = Tokenizer.from_file(str(paths["tokenizer.json"]))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        self.sess = ort.InferenceSession(str(paths["model.onnx"]), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    @staticmethod
    def _download(model_dir: Path) -> dict:
        """First run on a new machine (e.g. the hosted app): fetch the model files from Hugging Face."""
        from huggingface_hub import hf_hub_download

        return {k: Path(hf_hub_download(HF_REPO, remote)) for k, remote in MODEL_FILES.items()}

    def encode(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i : i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]
            summed = (hidden * mask[..., None]).sum(1)
            vecs = summed / np.clip(mask.sum(1, keepdims=True), 1, None)
            out.append(vecs / np.linalg.norm(vecs, axis=1, keepdims=True))
        return np.vstack(out).astype("float32")


def passage_text(s: dict) -> str:
    return f"passage: {s['law']} {s['year']}, section {s['section']}: {s['heading']}. {s['text']}"


def heading_text(s: dict) -> str:
    return f"passage: {s['law']}, section {s['section']}: {s['heading']}"


def build_index():
    """Two vectors per section: the full text (first 512 tokens) and the heading alone. Long sections are cut
    at 512 tokens by the model, so the heading vector keeps their subject findable."""
    import faiss

    sections = load_sections()
    emb = Embedder()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in (("sections", passage_text), ("headings", heading_text)):
        vecs = emb.encode([fn(s) for s in sections])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(INDEX_DIR / f"{name}.faiss"))
    plain = json.loads(PLAIN_QUESTIONS.read_text(encoding="utf-8"))
    pairs = [(i, q) for i, s in enumerate(sections) for q in plain.get(s["id"], [])]
    # Half precision: 4 vectors per section would otherwise be a 7 MB file
    index = faiss.IndexScalarQuantizer(vecs.shape[1], faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    index.add(emb.encode([f"passage: {q}" for _, q in pairs]))
    faiss.write_index(index, str(INDEX_DIR / "questions.faiss"))
    (INDEX_DIR / "question_sections.json").write_text(json.dumps([i for i, _ in pairs]), encoding="utf-8")
    (INDEX_DIR / "ids.json").write_text(json.dumps([s["id"] for s in sections]), encoding="utf-8")
    print(f"indexed {len(sections)} sections, {vecs.shape[1]} dimensions")


# ---------------------------------------------------------------- word search

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an the of to in on for by and or is are be was were it this that with as at from under any shall may such "
    # question words, which say nothing about the subject
    "what when where which who whom how why can could do does did i me my we our you your he his she her they their them "
    "someone somebody person people if there have has had will would should about law say etc s".split()
)
_stem = snowballstemmer.stemmer("english").stemWord


def words(text: str) -> list[str]:
    """Word stems, so "threatening" matches "threat" and "house trespass" matches "house-trespass"."""
    return [_stem(w) for w in TOKEN.findall(text.lower()) if w not in STOP]


# ---------------------------------------------------------------- hybrid search

class LawSearch:
    def __init__(self, embedder: Embedder | None = None):
        import faiss
        from rank_bm25 import BM25Okapi

        self.sections = load_sections()
        ids = json.loads((INDEX_DIR / "ids.json").read_text(encoding="utf-8"))
        if ids != [s["id"] for s in self.sections]:
            raise RuntimeError("The saved index does not match data/sections.jsonl. Run: python -m utils.search build")
        self.index = faiss.read_index(str(INDEX_DIR / "sections.faiss"))
        self.head_index = faiss.read_index(str(INDEX_DIR / "headings.faiss"))
        self.question_index = faiss.read_index(str(INDEX_DIR / "questions.faiss"))
        self.question_sections = json.loads((INDEX_DIR / "question_sections.json").read_text(encoding="utf-8"))
        plain = json.loads(PLAIN_QUESTIONS.read_text(encoding="utf-8"))
        self.embedder = embedder or Embedder()
        self.bm25 = BM25Okapi([words(f"{s['law']} {s['heading']} {s['heading']} {s['text']}") for s in self.sections])
        # Word search over the plain questions, next to the one over the law text
        self.plain_bm25 = BM25Okapi([words(f"{s['heading']} {' '.join(plain.get(s['id'], []))}") for s in self.sections])
        self.heading_words = [set(words(s["heading"])) for s in self.sections]
        self.by_law_num: dict[tuple[str, str], list[int]] = {}
        for i, s in enumerate(self.sections):
            self.by_law_num.setdefault((s["law_id"], norm_num(s["section"])), []).append(i)

    def allowed(self, province: str) -> np.ndarray:
        """Federal laws apply everywhere; a province's own laws only when that province is chosen."""
        return np.array([s["province"] == "Federal" or s["province"] == province for s in self.sections])

    def laws_named(self, question: str) -> list[str]:
        q = question.lower()
        return [law for law, names in LAW_ALIASES.items() if any(n in q for n in names)]

    def exact_sections(self, question: str, ok: np.ndarray) -> list[int]:
        nums = [norm_num(a or b) for a, b in SECTION_REF.findall(question)]
        if not nums:
            return []
        named = self.laws_named(question) or (["ppc_1860"] if re.search(r"ppc", question, re.I) else [])
        hits = []
        for n in nums:
            laws = named or sorted({s["law_id"] for s in self.sections})
            for law in laws:
                for i in self.by_law_num.get((law, n), []):
                    if ok[i]:
                        hits.append(i)
        return hits

    def heading_scores(self, phrases: list[list[str]]) -> np.ndarray:
        """How closely each heading matches the question, counting rare words more. A heading with extra words
        ("House-trespass by night after preparation for hurt") scores lower than the plain one
        ("House-trespass"), so the basic offence comes before its aggravated versions.
        The question and each legal term added to it are compared on their own; the best match counts."""
        idf = self.bm25.idf
        weight = lambda ws: sum(max(idf.get(w, 0.0), 0.0) for w in ws)
        totals = [(set(p), weight(set(p))) for p in phrases if p]
        scores = np.zeros(len(self.sections))
        for i, heading in enumerate(self.heading_words):
            size = weight(heading)
            for asked, total in totals:
                both = weight(asked & heading)
                if both:
                    scores[i] = max(scores[i], 2 * both / (total + size))
        return scores

    def search(self, question: str, province: str = "Punjab", k: int = 5) -> list[Hit]:
        ok = self.allowed(province)
        n = len(self.sections)

        query = expand(question)
        qv = self.embedder.encode([f"query: {query}"])
        _, order = self.index.search(qv, n)
        vec_rank = [i for i in order[0] if ok[i]]
        _, horder = self.head_index.search(qv, n)
        head_rank = [i for i in horder[0] if ok[i]]

        # Each section's best-matching plain question decides its place
        _, qorder = self.question_index.search(qv, 400)
        plain_rank = [i for i in dict.fromkeys(self.question_sections[j] for j in qorder[0]) if ok[i]]

        query_words = words(query)
        bm = self.bm25.get_scores(query_words)
        word_rank = [i for i in np.argsort(-bm) if ok[i] and bm[i] > 0]

        pbm = self.plain_bm25.get_scores(query_words)
        plain_word_rank = [i for i in np.argsort(-pbm) if ok[i] and pbm[i] > 0]
        hs = self.heading_scores([words(question)] + [words(t) for t in legal_terms(question)])
        title_rank = [i for i in np.argsort(-hs, kind="stable") if ok[i] and hs[i] > 0]

        fused: dict[int, float] = {}
        for ranking, weight in ((vec_rank, 1), (head_rank, 1), (word_rank, 1), (title_rank, TITLE_WEIGHT),
                                (plain_rank, 1), (plain_word_rank, 1)):
            for rank, i in enumerate(ranking[:100]):
                fused[i] = fused.get(i, 0) + weight / (RRF_K + rank + 1)

        # A law named in the question ("rent act", "PPC") gets a small lift.
        named = set(self.laws_named(question))
        for i in fused:
            if self.sections[i]["law_id"] in named:
                fused[i] += 0.01

        hits, seen = [], set()
        for i in self.exact_sections(question, ok):
            hits.append(Hit(self.sections[i], 1.0, "section number in question"))
            seen.add(i)
        for i, score in sorted(fused.items(), key=lambda x: -x[1]):
            if i not in seen:
                hits.append(Hit(self.sections[i], score, "meaning + words"))
                seen.add(i)
            if len(hits) >= k:
                break
        return hits[:k]


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build_index()
    else:
        s = LawSearch()
        for h in s.search(" ".join(sys.argv[1:])):
            print(f"{h.score:.4f}  {h.section['law']} {h.section['year']} s.{h.section['section']}  {h.section['heading']}")
