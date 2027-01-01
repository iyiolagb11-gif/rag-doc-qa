"""Command-line RAG document Q&A.

Run interactively:
    python main.py

Ask one question and exit (handy for demos/tests):
    python main.py --question "How much does AC servicing cost?"

See README.md for setup, swapping in real documents, and examples.
"""

import argparse
from pathlib import Path

from answering import answer_question
from index import RagIndex

BASE_DIR = Path(__file__).parent


def print_result(question, result, index):
    print(f"\nQuestion: {question}")
    print("\nRetrieved chunks:")
    for rank, item in enumerate(result.retrieved, 1):
        snippet = " ".join(item.chunk.text.split())[:200]
        print(f"  {rank}. score={item.score:.3f} {item.chunk.citation}")
        print(f"     {snippet}")
    print(f"\nAnswer (mode: {index.mode}"
          f"{', phrased by Gemini' if result.used_gemini else ''}):")
    print(result.text)


def main():
    parser = argparse.ArgumentParser(description="Local RAG document Q&A")
    parser.add_argument("--docs", default=str(BASE_DIR / "docs"),
                        help="Folder of .txt/.md files (default: docs/)")
    parser.add_argument("--index-dir", default=str(BASE_DIR / "vector_index"),
                        help="Local vector index folder (git-ignored)")
    parser.add_argument("--question", default=None,
                        help="Ask one question and exit")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Chunks to retrieve (default: 3)")
    parser.add_argument("--embedding-mode", default=None,
                        choices=["auto", "tfidf", "semantic"],
                        help="auto (default): semantic if already local, "
                             "else TF-IDF fallback with no download")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 10:
        parser.error("--top-k must be between 1 and 10")

    index = RagIndex.build(args.docs, args.index_dir,
                           embedding_mode=args.embedding_mode)
    files = sorted({c.source for c in index.chunks})
    print("=== RAG document Q&A ===")
    print(f"Documents: {len(index.chunks)} chunks from {len(files)} file(s) "
          f"in {args.docs}")
    print(f"Embedding mode: {index.mode} - {index.mode_reason}")
    print(f"Similarity threshold: {index.threshold} "
          f"(below this the app refuses instead of guessing)")

    if args.question:
        result = answer_question(args.question, index, top_k=args.top_k)
        print_result(args.question, result, index)
        return 0

    print("Type a question, or 'quit' to exit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if question.lower() in ("quit", "exit", "q"):
            print("Bye.")
            return 0
        if not question:
            continue
        result = answer_question(question, index, top_k=args.top_k)
        print_result(question, result, index)


if __name__ == "__main__":
    raise SystemExit(main())
