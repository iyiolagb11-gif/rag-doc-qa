"""Build a local vector index over the chunks and search it.

Two embedding modes:

1. Semantic (preferred when already available locally):
   sentence-transformers (all-MiniLM-L6-v2) + Chroma, stored on disk
   under vector_index/chroma/. In "auto" mode the model is loaded with
   local_files_only=True, so we NEVER trigger a large download on
   limited mobile data. Pass --embedding-mode semantic to explicitly
   allow the download.

2. TF-IDF fallback (core build, no downloads, no API key):
   scikit-learn TF-IDF vectors + cosine similarity, cached under
   vector_index/tfidf/ and rebuilt automatically if docs/ changes.

Similarity thresholds (a top score below this means "I do not know"):
    TF-IDF cosine:    0.15
    Semantic cosine:  0.35
"""

import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chunking import chunk_documents
from loader import load_documents

SEMANTIC_MODEL = "all-MiniLM-L6-v2"
TFIDF_THRESHOLD = 0.15
SEMANTIC_THRESHOLD = 0.35


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: object  # chunking.Chunk
    score: float  # cosine similarity, 0..1


class RagIndex:
    def __init__(self, chunks, mode, mode_reason, threshold,
                 vectorizer=None, matrix=None, embedder=None, collection=None):
        self.chunks = chunks
        self.mode = mode  # "tfidf" or "semantic"
        self.mode_reason = mode_reason
        self.threshold = threshold
        self._vectorizer = vectorizer
        self._matrix = matrix
        self._embedder = embedder
        self._collection = collection

    # -- construction --------------------------------------------------

    @classmethod
    def build(cls, docs_dir, index_dir="vector_index", embedding_mode=None,
              chunk_size=500, overlap=80):
        documents = load_documents(docs_dir)
        chunks = chunk_documents(documents, chunk_size, overlap)
        if not chunks:
            raise ValueError("Documents are empty after chunking. "
                             "Add some text to the files in docs/.")

        requested = (embedding_mode or os.environ.get("RAG_EMBEDDING_MODE")
                     or "auto").lower()
        if requested in ("tfidf", "tf-idf"):
            return cls._build_tfidf(chunks, documents, Path(index_dir),
                                    chunk_size, overlap,
                                    "TF-IDF (scikit-learn), selected by request")

        if requested == "semantic":
            try:
                return cls._build_semantic(chunks, Path(index_dir),
                                           allow_download=True)
            except Exception as exc:  # fall back rather than crash
                reason = (f"semantic mode failed ({exc}); "
                          "falling back to TF-IDF")
                print(f"[embedding] {reason}")
                return cls._build_tfidf(chunks, documents, Path(index_dir),
                                        chunk_size, overlap, reason)

        # auto: use semantic only if it is already available locally.
        try:
            return cls._build_semantic(chunks, Path(index_dir),
                                       allow_download=False)
        except Exception as exc:
            reason = ("semantic model/Chroma not available locally "
                      f"({type(exc).__name__}); using TF-IDF fallback "
                      "without downloading anything")
            return cls._build_tfidf(chunks, documents, Path(index_dir),
                                    chunk_size, overlap, reason)

    @classmethod
    def _build_tfidf(cls, chunks, documents, index_dir, chunk_size, overlap,
                     reason):
        cache_dir = index_dir / "tfidf"
        fingerprint = cls._fingerprint(documents, chunk_size, overlap)
        cache_file = cache_dir / "tfidf_index.pkl"
        manifest_file = cache_dir / "manifest.json"

        # Reuse the cached index only if the documents are unchanged.
        try:
            if manifest_file.exists() and cache_file.exists():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest.get("fingerprint") == fingerprint:
                    with open(cache_file, "rb") as fh:
                        vectorizer, matrix = pickle.load(fh)
                    return cls(chunks, "tfidf", reason, TFIDF_THRESHOLD,
                               vectorizer=vectorizer, matrix=matrix)
        except Exception:
            pass  # corrupt cache -> rebuild below

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([c.text for c in chunks])

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "wb") as fh:
                pickle.dump((vectorizer, matrix), fh)
            manifest_file.write_text(
                json.dumps({"mode": "tfidf", "fingerprint": fingerprint}),
                encoding="utf-8")
        except Exception as exc:
            print(f"[embedding] Could not cache TF-IDF index ({exc}); "
                  "continuing with in-memory index.")

        return cls(chunks, "tfidf", reason, TFIDF_THRESHOLD,
                   vectorizer=vectorizer, matrix=matrix)

    @classmethod
    def _build_semantic(cls, chunks, index_dir, allow_download):
        import chromadb  # optional dependency
        from sentence_transformers import SentenceTransformer  # optional

        if allow_download:
            embedder = SentenceTransformer(SEMANTIC_MODEL)
            reason = f"semantic embeddings ({SEMANTIC_MODEL}) via Chroma"
        else:
            # local_files_only=True: never download in auto mode.
            embedder = SentenceTransformer(SEMANTIC_MODEL, local_files_only=True)
            reason = (f"semantic embeddings ({SEMANTIC_MODEL} + Chroma), "
                      "already cached locally")

        client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
        try:
            client.delete_collection("docs")
        except Exception:
            pass  # collection did not exist yet
        collection = client.get_or_create_collection(
            name="docs", metadata={"hnsw:space": "cosine"})
        embeddings = embedder.encode(
            [c.text for c in chunks], normalize_embeddings=True).tolist()
        collection.upsert(
            ids=[f"{c.source}:{c.chunk_number}" for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[{"source": c.source, "chunk_number": c.chunk_number}
                       for c in chunks],
        )
        return cls(chunks, "semantic", reason, SEMANTIC_THRESHOLD,
                   embedder=embedder, collection=collection)

    @staticmethod
    def _fingerprint(documents, chunk_size, overlap):
        h = hashlib.sha256()
        h.update(f"{chunk_size}:{overlap}".encode())
        for doc in documents:
            h.update(doc.source.encode())
            h.update(doc.text.encode("utf-8"))
        return h.hexdigest()

    # -- search ----------------------------------------------------------

    def search(self, query, top_k=3):
        if not query.strip():
            raise ValueError("Question is empty.")
        top_k = max(1, min(top_k, len(self.chunks)))

        if self.mode == "semantic":
            return self._search_semantic(query, top_k)

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        best = np.argsort(scores)[::-1][:top_k]
        return [RetrievedChunk(self.chunks[i], float(scores[i])) for i in best]

    def _search_semantic(self, query, top_k):
        from chunking import Chunk

        query_embedding = self._embedder.encode(
            [query], normalize_embeddings=True).tolist()
        result = self._collection.query(
            query_embeddings=query_embedding, n_results=top_k)
        retrieved = []
        for doc, meta, distance in zip(
                result["documents"][0], result["metadatas"][0],
                result["distances"][0]):
            chunk = Chunk(doc, meta["source"], int(meta["chunk_number"]))
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            retrieved.append(RetrievedChunk(chunk, similarity))
        return retrieved
