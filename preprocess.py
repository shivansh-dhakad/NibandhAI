import re
import unicodedata
from typing import TypedDict, List

# State schemas
class ParagraphInfo(TypedDict):
    id: str
    text: str
    word_count: int
    sentence_count: int
    sentences: List[str]


class Metadata(TypedDict):
    contains_quotes: bool
    contains_statistics: bool
    contains_questions: bool
    contains_bullets: bool
    quote_count: int
    statistic_count: int
    question_count: int
    avg_sentence_length: float 


class PreprocessedEssay(TypedDict):
    topic: str
    essay: str
    word_count: int
    sentence_count: int
    paragraph_count: int
    paragraphs: List[ParagraphInfo]
    metadata: Metadata


# Input normalization

def normalize_text(text: str) -> str:
    if not text:
        return ""

    # Unicode normalize (handles composed/decomposed accented chars etc.)
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Non-breaking space / other odd whitespace -> regular space
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    # Strip trailing whitespace on each line, collapse 3+ blank lines to 2
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Collapse runs of spaces/tabs (but not newlines) into one space
    text = re.sub(r'[ \t]{2,}', ' ', text)

    return text.strip()

# Sentence splitting
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "eg", "ie", "no", "art", "sec", "para", "govt", "dept", "approx",
    "fig", "vol", "pp", "cf", "al",
}

_DECIMAL_RE = re.compile(r'(?<=\d)\.(?=\d)')
_BOUNDARY_RE = re.compile(
    r'([.!?]+[\"\'\u2019\u201d\)]*)' 
    r'(\s+)'
    r'(?=[A-Z0-9"\u2018\u201c\u2019\(])' 
)


def _protect_abbreviations(text: str) -> str:
    def repl(match):
        word = match.group(1)
        if word.lower() in _ABBREVIATIONS:
            return word + "<PERIOD>"
        return match.group(0)

    return re.sub(r'\b([A-Za-z]+)\.', repl, text)


def split_sentences(text: str) -> List[str]:
    if not text.strip():
        return []

    protected = _protect_abbreviations(text)
    protected = _DECIMAL_RE.sub("<DECIMAL>", protected)  # protect "10.5%"

    marked = _BOUNDARY_RE.sub(r'\1<SPLIT>', protected)

    raw_sentences = marked.split("<SPLIT>")

    sentences = []
    for s in raw_sentences:
        s = s.replace("<PERIOD>", ".").replace("<DECIMAL>", ".").strip()
        if s:
            sentences.append(s)
    return sentences


# Paragraph splitting
def split_paragraphs(text: str) -> List[str]:
    """Split on blank lines. Falls back to single-newline split if the
    essay was pasted without blank-line separation between paragraphs."""
    text = text.strip()
    if not text:
        return []

    blocks = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]

    if len(blocks) > 1:
        return blocks
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines if len(lines) > 1 else [text]

# Word counting
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'\u2019][A-Za-z0-9]+)*")
def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))

# Metadata detection
_QUOTE_PAIR_RE = re.compile(
    r'"[^"\n]{3,}"'
    r'|\u201c[^\u201d\n]{3,}\u201d'
)

_STAT_RE = re.compile(
    r'\d+(?:\.\d+)?\s*(?:%|percent|per cent|crore|lakh|billion|million|trillion)'
    r'|\b(?:19|20)\d{2}\b'          # years
    r'|\bRs\.?\s*\d'                # currency
    r'|\b\d+(?:\.\d+)?\s*(?:times|fold)\b',
    re.IGNORECASE,
)

_BULLET_RE = re.compile(
    r'^\s*([-*\u2022\u2023\u25e6]|\d+[.)]|[a-zA-Z][.)])\s+',
    re.MULTILINE,
)


def detect_metadata(text: str, total_words: int, total_sentences: int) -> Metadata:
    quote_matches = _QUOTE_PAIR_RE.findall(text)
    stat_matches = _STAT_RE.findall(text)
    question_count = text.count("?")

    return {
        "contains_quotes": len(quote_matches) > 0,
        "contains_statistics": len(stat_matches) > 0,
        "contains_questions": question_count > 0,
        "contains_bullets": bool(_BULLET_RE.search(text)),
        "quote_count": len(quote_matches),
        "statistic_count": len(stat_matches),
        "question_count": question_count,
        "avg_sentence_length": round(total_words / total_sentences, 1) if total_sentences else 0.0,
    }

# Main preprocessing function
def preprocess_essay(topic: str, essay: str) -> PreprocessedEssay:
    essay_clean = normalize_text(essay)
    topic_clean = normalize_text(topic)

    paragraph_texts = split_paragraphs(essay_clean)

    paragraphs: List[ParagraphInfo] = []
    total_sentences = 0
    total_words = 0

    for i, para_text in enumerate(paragraph_texts, start=1):
        sentences = split_sentences(para_text)
        p_word_count = count_words(para_text)
        p_sentence_count = len(sentences)

        paragraphs.append({
            "id": f"P{i}",
            "text": para_text,
            "word_count": p_word_count,
            "sentence_count": p_sentence_count,
            "sentences": sentences,
        })

        total_words += p_word_count
        total_sentences += p_sentence_count

    return {
        "topic": topic_clean,
        "essay": essay_clean,
        "word_count": total_words,
        "sentence_count": total_sentences,
        "paragraph_count": len(paragraphs),
        "paragraphs": paragraphs,
        "metadata": detect_metadata(essay_clean, total_words, total_sentences),
    }


# LangGraph node wrapper

def preprocess_node(state: dict) -> dict:
    topic = state.get("topic", "")
    essay = state.get("essay", "")

    if not essay or not essay.strip():
        raise ValueError("preprocess_node: 'essay' is empty in state")
    if not topic or not topic.strip():
        raise ValueError("preprocess_node: 'topic' is empty in state")

    return preprocess_essay(topic, essay)