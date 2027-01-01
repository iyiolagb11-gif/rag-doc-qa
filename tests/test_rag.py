"""Tests for the RAG build. Run from the project root:

    python -m unittest discover -s tests -v

Uses the TF-IDF mode explicitly so tests never trigger a model
download and always run offline.
"""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from answering import I_DO_NOT_KNOW, answer_question  # noqa: E402
from chunking import chunk_text  # noqa: E402
from index import RagIndex  # noqa: E402

DOCS_DIR = PROJECT_ROOT / "docs"


class ChunkingTests(unittest.TestCase):
    def test_chunking_keeps_source_and_numbers(self):
        text = "Word " * 300  # ~1500 characters, needs several chunks
        chunks = chunk_text(text, "sample.md", chunk_size=500, overlap=80)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.source, "sample.md")
            self.assertLessEqual(len(chunk.text), 500)
        self.assertEqual(
            [c.chunk_number for c in chunks],
            list(range(1, len(chunks) + 1)),
        )
        self.assertEqual(
            chunks[0].citation, "[source: sample.md, chunk 1]")

    def test_chunks_overlap(self):
        text = " ".join(f"token{i}" for i in range(300))
        chunks = chunk_text(text, "overlap.md", chunk_size=500, overlap=80)
        self.assertGreater(len(chunks), 1)
        # The end of chunk 1 should reappear at the start of chunk 2.
        self.assertIn(chunks[0].text[-40:], chunks[1].text)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.index = RagIndex.build(
            DOCS_DIR, cls._tmp.name, embedding_mode="tfidf")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_known_question_retrieves_right_document(self):
        result = self.index.search("How long is the workmanship warranty?")
        self.assertTrue(result)
        self.assertEqual(result[0].chunk.source, "warranty-policy.md")
        self.assertGreaterEqual(result[0].score, self.index.threshold)

    def test_price_question_retrieves_services_document(self):
        result = answer_question(
            "How much does air conditioner servicing cost per unit?",
            self.index)
        self.assertFalse(result.refused)
        self.assertIn("NGN 40,000", result.text)
        self.assertIn("[source: services-and-prices.md, chunk", result.text)

    def test_answerable_question_is_cited(self):
        result = answer_question(
            "How long is the workmanship warranty on repairs?", self.index)
        self.assertFalse(result.refused)
        self.assertIn("90-day", result.text)
        self.assertIn("[source: warranty-policy.md, chunk", result.text)

    def test_unrelated_question_is_refused(self):
        result = answer_question(
            "Can you book a flight to Paris and tell me a pasta recipe?",
            self.index)
        self.assertTrue(result.refused)
        self.assertIn(I_DO_NOT_KNOW, result.text)


if __name__ == "__main__":
    unittest.main()
