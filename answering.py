"""Turn retrieved chunks into a cited answer — without inventing facts.

Default (no API key): extractive answers. Each claim is a sentence
copied verbatim from a retrieved chunk, followed by its citation.

Optional: if GEMINI_API_KEY (or GOOGLE_API_KEY) is set in the
environment, Gemini phrases the answer using ONLY the retrieved
chunks. The key is read from the environment only — never hardcode
it, never commit it. Any Gemini failure falls back to extractive.
"""

import json
import os
import re
import urllib.request
from dataclasses import dataclass

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "me", "much", "of", "on", "or",
    "the", "to", "what", "when", "where", "who", "why", "with", "you",
    "your", "please", "tell",
}

I_DO_NOT_KNOW = "I do not know from the documents provided."


@dataclass(frozen=True)
class AnswerResult:
    text: str
    retrieved: list  # list[index.RetrievedChunk], best first
    refused: bool
    used_gemini: bool = False


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = set()
    for w in words:
        if w in STOPWORDS:
            continue
        # Very light stemming so "repairs" matches "repair".
        if len(w) > 4 and w.endswith("s"):
            w = w[:-1]
        tokens.add(w)
    return tokens


def _sentences(text):
    # Docs are often hard-wrapped mid-sentence. Re-join wrapped lines
    # into logical lines first (a bullet or paragraph is one logical
    # line), drop headings/blockquotes, then split into sentences.
    logical_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ">")):
            continue
        if line.startswith(("- ", "* ")):
            logical_lines.append(line[2:].strip())
        elif logical_lines:
            logical_lines[-1] += " " + line
        else:
            logical_lines.append(line)

    sentences = []
    for line in logical_lines:
        sentences.extend(
            p.strip() for p in re.findall(r"[^.!?]+[.!?]?|[^.!?]+$", line)
            if p.strip())
    return sentences


def _best_sentence(chunk_text, query_tokens):
    sentences = _sentences(chunk_text)
    if not sentences:
        return chunk_text.strip()
    best, best_score = sentences[0], None
    for sentence in sentences:
        # Most query words wins; on a tie prefer the longer (more
        # informative) sentence over a short heading like "Warranty".
        score = (len(_tokens(sentence) & query_tokens), len(sentence))
        if best_score is None or score > best_score:
            best, best_score = sentence, score
    return best


def _extractive_answer(question, relevant):
    query_tokens = _tokens(question)
    lines = []
    for item in relevant:
        sentence = _best_sentence(item.chunk.text, query_tokens)
        if sentence:
            lines.append(f"- {sentence} {item.chunk.citation}")
    return "\n".join(lines)


def _gemini_answer(question, relevant):
    """Phrase the answer with Gemini, or return None to fall back."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None

    context = "\n\n".join(
        f"{item.chunk.citation}\n{item.chunk.text}" for item in relevant)
    prompt = (
        "Answer the question using ONLY the context chunks below. "
        "Do not use any outside knowledge. After every claim, add its "
        "citation exactly as given, e.g. [source: file.md, chunk 1]. "
        "If the context does not answer the question, reply exactly: "
        f"{I_DO_NOT_KNOW}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = "".join(
            part.get("text", "")
            for part in data["candidates"][0]["content"]["parts"]
        ).strip()
    except Exception as exc:
        print(f"[gemini] Optional phrasing failed ({exc}); "
              "falling back to extractive answer.")
        return None

    if not text or "[source:" not in text:
        print("[gemini] Response had no citations; "
              "falling back to extractive answer.")
        return None
    return text


def answer_question(question, index, top_k=3):
    """Retrieve top chunks; refuse below threshold; else build answer."""
    if not question.strip():
        raise ValueError("Question is empty.")

    retrieved = index.search(question, top_k=top_k)
    relevant = [r for r in retrieved if r.score >= index.threshold]

    if not relevant:
        top = retrieved[0].score if retrieved else 0.0
        text = (
            f"{I_DO_NOT_KNOW} No retrieved chunk was relevant enough "
            f"(top similarity {top:.2f} is below the "
            f"{index.threshold:.2f} threshold for {index.mode} mode). "
            "Try rewording, or check that the answer is in docs/."
        )
        return AnswerResult(text, retrieved, refused=True)

    gemini_text = _gemini_answer(question, relevant)
    if gemini_text:
        return AnswerResult(gemini_text, retrieved, refused=False,
                            used_gemini=True)

    return AnswerResult(_extractive_answer(question, relevant),
                        retrieved, refused=False)
