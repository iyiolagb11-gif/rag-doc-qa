# RAG Document Q&A (local, no API key needed)

A small local retrieval-augmented generation (RAG) agent for learning:
you ask a question in plain English, it searches your documents,
answers **only from what it retrieved**, cites every claim, and says
"I do not know" instead of guessing when nothing matches well enough.

Pipeline: `docs/` files -> overlapping chunks (500 chars, 80 overlap,
each chunk keeps its filename + chunk number) -> local vector index ->
top-3 chunks by cosine similarity -> cited extractive answer
(or Gemini-phrased, only if you set a key) -> refuse below threshold.

## Quick start

```bash
cd rag-doc-qa
pip install -r requirements.txt
python main.py
```

Then type a question, or `quit` to exit. One-shot mode:

```bash
python main.py --question "How much does air conditioner servicing cost?"
```

The startup banner always prints which embedding mode is running and
the similarity threshold in use.

## Files

| File | What it does |
|---|---|
| `main.py` | Command-line interface (interactive loop + `--question`) |
| `loader.py` | Loads `.txt` / `.md` / `.markdown` files from `docs/` |
| `chunking.py` | Splits text into overlapping 500-char chunks with citations |
| `index.py` | Vector index: semantic embeddings (Chroma) or TF-IDF fallback |
| `answering.py` | Builds cited answers; refuses below threshold; optional Gemini |
| `docs/` | Sample documents (replace these with your own) |
| `tests/test_rag.py` | unittest suite (chunking, retrieval, refusal) |

## Swapping in your real documents

1. Put your `.txt` or `.md` files in `docs/` (replace the three sample
   files, or add yours alongside them).
2. Restart the app. That's it — no code changes.

The TF-IDF index is cached under `vector_index/tfidf/` with a hash of
your documents, so edits are detected and the index rebuilds
automatically. To force a clean rebuild, delete `vector_index/`.

## Embedding modes (and which one ran)

| Mode | How | Threshold |
|---|---|---|
| Semantic (preferred) | sentence-transformers `all-MiniLM-L6-v2` + Chroma in `vector_index/chroma/` | 0.35 |
| TF-IDF fallback | scikit-learn TF-IDF + cosine similarity, fully offline | 0.15 |

In the default `auto` mode, semantic embeddings are used **only if
the packages and model are already on this machine** — it loads with
`local_files_only=True`, so it never triggers a large download on
limited mobile data. `--embedding-mode semantic` explicitly allows
the download (`pip install -r requirements-semantic.txt` first);
`--embedding-mode tfidf` forces the fallback.

**Last verified run (1 Jan 2027, this machine): TF-IDF fallback ran**,
because Chroma/sentence-transformers are not installed locally and no
model is cached — exactly the designed fallback behaviour. Either
mode counts for the build; semantic is the upgrade when data allows.

## Optional Gemini phrasing (no key = fully functional)

If `GEMINI_API_KEY` is already in your environment, Gemini phrases
the final answer using only the retrieved chunks, with citations.
Keys come from environment variables only — never hardcode or commit
them (see `.gitignore` and `.env.example`). Without a key, answers
are extractive: sentences copied verbatim from the chunks. Any
Gemini/network failure falls back to extractive.

```bash
# PowerShell example (value stays in your shell only)
$env:GEMINI_API_KEY = "..."
python main.py
```

## Example questions

Sample documents are for a fictional Lagos home-services business,
"HomeFix Lagos". Replace them and these examples change accordingly.

1. **Answerable:** "How long is the workmanship warranty on repairs?"
   -> "All repair labour carries a 90-day workmanship warranty..."
   `[source: warranty-policy.md, chunk 1]` (observed live, score 0.37)
2. **Price:** "How much does air conditioner servicing cost per unit?"
   -> "Air conditioner servicing costs NGN 40,000 per indoor unit."
   `[source: services-and-prices.md, chunk 2]` (observed live, score 0.20)
3. **Must refuse:** "Can you book a flight to Paris and tell me a
   pasta recipe?"
   -> "I do not know from the documents provided." (top score 0.00,
   below the 0.15 threshold; observed live)

## Tests

```bash
python -m unittest discover -s tests -v
```

Checks that chunking keeps source names/numbers and overlaps, a known
question retrieves the right document, a price question returns the
right figure with a citation, and an unrelated question is refused.
Tests force TF-IDF mode so they never download anything.

## Before pushing to GitHub

`.gitignore` already excludes `.env`, `__pycache__/`, and the
`vector_index/` folder. Still check first:

```bash
git status
```

Make sure no `.env`, API keys, or `vector_index/` files are staged.
