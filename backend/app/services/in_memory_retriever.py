from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

import numpy as np

from backend.app.core.config import Settings
from backend.app.core.schemas import EvidenceChunk
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.regulatory_corpus import RegulatoryCorpusLoader

logger = logging.getLogger(__name__)


@dataclass
class RetrievalState:
    chunks: list[EvidenceChunk]
    warnings: list[str]
    source_manifests: list[dict]
    corpus_sha256: str
    faiss_index: object
    bm25: object


class InMemoryRetriever:
    """Live-source regulatory retrieval with an ephemeral FAISS/BM25 index."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self._state: RetrievalState | None = None
        self._lock = threading.RLock()

    @property
    def warnings(self) -> list[str]:
        return list(self._ensure_state().warnings)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self._ensure_state().chunks})

    @property
    def source_manifests(self) -> list[dict]:
        return list(self._ensure_state().source_manifests)

    @property
    def corpus_sha256(self) -> str:
        return self._ensure_state().corpus_sha256

    def rebuild(self) -> None:
        with self._lock:
            self._state = self._build_state()

    def retrieve(self, query: str, k: int | None = None, method: str = "faiss") -> list[EvidenceChunk]:
        state = self._ensure_state()
        k = min(k or self.settings.top_k_retrieval, len(state.chunks))
        if method == "bm25":
            return self._bm25(state, query, k)
        if method != "faiss":
            raise ValueError("retrieval method must be 'faiss' or 'bm25'")
        vector = self._embed([query])
        distances, indices = state.faiss_index.search(vector, k)
        output = []
        for distance, index in zip(distances[0], indices[0]):
            if index < 0:
                continue
            chunk = state.chunks[int(index)].model_copy(deep=True)
            chunk.retrieval_score = float(1 / (1 + max(float(distance), 0)))
            output.append(chunk)
        return output

    def _bm25(self, state: RetrievalState, query: str, k: int) -> list[EvidenceChunk]:
        scores = state.bm25.get_scores(_tokens(query))
        best = np.argsort(scores)[::-1][:k]
        max_score = float(max(scores)) if len(scores) else 0.0
        output = []
        for index in best:
            chunk = state.chunks[int(index)].model_copy(deep=True)
            chunk.retrieval_score = float(scores[index]) / max_score if max_score > 0 else 0.0
            output.append(chunk)
        return output

    def _ensure_state(self) -> RetrievalState:
        with self._lock:
            if self._state is None:
                self._state = self._build_state()
            return self._state

    def _build_state(self) -> RetrievalState:
        import faiss
        from rank_bm25 import BM25Okapi
        corpus = RegulatoryCorpusLoader(self.settings).load()
        matrix = self._embed([c.text for c in corpus.chunks])
        index = faiss.IndexFlatL2(self.settings.embedding_dimensions)
        index.add(matrix)
        bm25 = BM25Okapi([_tokens(c.text) for c in corpus.chunks])
        logger.info("Built ephemeral FAISS Flat-L2 index with %d chunks", len(corpus.chunks))
        return RetrievalState(corpus.chunks, corpus.warnings, corpus.source_manifests, corpus.corpus_sha256, index, bm25)

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.settings.embedding_dimensions), dtype="float32")
        client = self.registry.openai()
        vectors = []
        for start in range(0, len(texts), self.settings.embedding_batch_size):
            batch = [x.replace("\x00", " ") for x in texts[start:start + self.settings.embedding_batch_size]]
            response = client.embeddings.create(model=self.settings.embedding_model, input=batch,
                                                dimensions=self.settings.embedding_dimensions, encoding_format="float")
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda x: x.index))
        matrix = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0, 1.0, norms)
        return np.ascontiguousarray(matrix, dtype="float32")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
