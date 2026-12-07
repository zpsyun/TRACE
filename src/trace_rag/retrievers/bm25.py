from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from .base import RetrievedDocument


@dataclass
class BM25QuerySolution:
    question: str
    docs: list[str]
    doc_scores: np.ndarray | None = None
    answer: str | None = None
    gold_answers: list[str] | None = None
    gold_docs: list[str] | None = None


def _split_title_text(doc: str) -> tuple[str, str]:
    title, sep, text = doc.partition("\n")
    if sep:
        return title, text
    return "", doc


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


class BM25Retriever:
    """Lightweight Okapi BM25 retriever for TRACE backend experiments."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, global_config: Any = None) -> None:
        self.k1 = k1
        self.b = b
        self.global_config = global_config
        self.docs: list[str] = []
        self.doc_ids: list[str] = []
        self.titles: list[str] = []
        self.texts: list[str] = []
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lengths: np.ndarray = np.array([], dtype=np.float32)
        self.avg_doc_length = 0.0
        self.idf: dict[str, float] = {}
        self.inverted_index: dict[str, list[int]] = {}

    def index(self, corpus: Sequence[str | dict[str, Any]]) -> None:
        docs = []
        doc_ids = []
        titles = []
        texts = []

        for idx, item in enumerate(corpus):
            if isinstance(item, str):
                title, text = _split_title_text(item)
                doc_id = str(idx)
                doc = item
            else:
                title = str(item.get("title", ""))
                text = str(item.get("text", ""))
                doc_id = str(item.get("id", idx))
                doc = f"{title}\n{text}" if title else text
            docs.append(doc)
            doc_ids.append(doc_id)
            titles.append(title)
            texts.append(text)

        self.docs = docs
        self.doc_ids = doc_ids
        self.titles = titles
        self.texts = texts

        self.doc_term_freqs = []
        doc_freqs: dict[str, int] = defaultdict(int)
        inverted: dict[str, list[int]] = defaultdict(list)
        doc_lengths = []

        for doc_idx, doc in enumerate(self.docs):
            tokens = _tokenize(doc)
            term_freqs = Counter(tokens)
            self.doc_term_freqs.append(term_freqs)
            doc_lengths.append(len(tokens))
            for term in term_freqs:
                doc_freqs[term] += 1
                inverted[term].append(doc_idx)

        num_docs = len(self.docs)
        self.doc_lengths = np.asarray(doc_lengths, dtype=np.float32)
        self.avg_doc_length = float(self.doc_lengths.mean()) if num_docs else 0.0
        self.idf = {
            term: math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for term, doc_freq in doc_freqs.items()
        }
        self.inverted_index = dict(inverted)

    def _score_query(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.docs), dtype=np.float32)
        if not self.docs or self.avg_doc_length <= 0:
            return scores

        query_terms = set(_tokenize(query))
        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx in self.inverted_index.get(term, []):
                freq = self.doc_term_freqs[doc_idx][term]
                doc_len = self.doc_lengths[doc_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / self.avg_doc_length)
                scores[doc_idx] += idf * (freq * (self.k1 + 1.0) / denom)
        return scores

    def retrieve(self, queries: Sequence[str], top_k: int) -> list[list[RetrievedDocument]]:
        results = []
        top_k = min(top_k, len(self.docs))
        for query in queries:
            scores = self._score_query(query)
            if top_k == 0:
                ranked_doc_ids = np.array([], dtype=np.int64)
            elif top_k >= len(scores):
                ranked_doc_ids = np.argsort(-scores)
            else:
                candidates = np.argpartition(-scores, top_k - 1)[:top_k]
                ranked_doc_ids = candidates[np.argsort(-scores[candidates])]

            docs = []
            for rank, doc_idx in enumerate(ranked_doc_ids[:top_k], start=1):
                docs.append(
                    RetrievedDocument(
                        doc_id=self.doc_ids[int(doc_idx)],
                        title=self.titles[int(doc_idx)],
                        text=self.texts[int(doc_idx)],
                        score=float(scores[int(doc_idx)]),
                        rank=rank,
                        metadata={"backend": "bm25", "raw_doc": self.docs[int(doc_idx)]},
                    )
                )
            results.append(docs)
        return results

    def retrieve_query_solutions(
        self,
        *,
        queries: Sequence[str],
        num_to_retrieve: int,
        gold_docs: list[list[str]] | None = None,
        parallel_workers: int = 1,
    ) -> list[BM25QuerySolution] | tuple[list[BM25QuerySolution], dict[str, Any]]:
        parallel_workers = max(1, int(parallel_workers or 1))

        def retrieve_one(query: str) -> BM25QuerySolution:
            docs = self.retrieve([query], top_k=num_to_retrieve)[0]
            return BM25QuerySolution(
                question=query,
                docs=[doc.metadata["raw_doc"] for doc in docs],
                doc_scores=np.asarray([doc.score for doc in docs], dtype=np.float32),
            )

        if parallel_workers == 1 or len(queries) <= 1:
            iterator = (retrieve_one(query) for query in queries)
            retrieval_results = list(tqdm(iterator, desc="BM25 Retrieving", total=len(queries)))
        else:
            with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                retrieval_results = list(
                    tqdm(
                        executor.map(retrieve_one, queries),
                        desc=f"BM25 Retrieving x{parallel_workers}",
                        total=len(queries),
                    )
                )

        if gold_docs is None:
            return retrieval_results

        overall_retrieval_result = calculate_recall_scores(
            gold_docs=gold_docs,
            retrieved_docs=[retrieval_result.docs for retrieval_result in retrieval_results],
            k_list=[1, 2, 5, 10, 20, 30, 50, 100, 150, 200],
        )
        return retrieval_results, overall_retrieval_result


def calculate_recall_scores(
    *,
    gold_docs: list[list[str]],
    retrieved_docs: list[list[str]],
    k_list: list[int],
) -> dict[str, float]:
    k_list = sorted(set(k_list))
    pooled = {f"Recall@{k}": 0.0 for k in k_list}
    if not gold_docs:
        return pooled

    for example_gold_docs, example_retrieved_docs in zip(gold_docs, retrieved_docs):
        gold_set = set(example_gold_docs)
        for k in k_list:
            top_k_docs = example_retrieved_docs[:k]
            if gold_set:
                pooled[f"Recall@{k}"] += len(set(top_k_docs) & gold_set) / len(gold_set)

    return {key: round(value / len(gold_docs), 4) for key, value in pooled.items()}
