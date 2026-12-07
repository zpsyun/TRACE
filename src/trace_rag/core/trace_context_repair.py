from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from tqdm import tqdm

from ..rerankers import CrossEncoderReranker

logger = logging.getLogger(__name__)


class TRACEContextRepair:
    """Budget-neutral context repair over an existing retriever top-k context.

    The class depends only on a config object, an LLM object with `infer`, and a
    retrieval callback. Both BM25 and dense pipelines use the same repair logic.
    """

    def __init__(self, *, config: Any, llm_model: Any, retrieve_fn: Any) -> None:
        self.config = config
        self.llm_model = llm_model
        self.retrieve_fn = retrieve_fn
        self.cross_encoder_reranker = self._build_cross_encoder_reranker()
        self.state_reader_errors: dict[int, dict[str, Any]] = {}
        self.state_reader_unresolved_errors: dict[int, dict[str, Any]] = {}

    def _build_cross_encoder_reranker(self) -> CrossEncoderReranker | None:
        model_name = str(
            getattr(
                self.config,
                "trace_cross_encoder_model",
                "BAAI/bge-reranker-v2-m3",
            )
            or "BAAI/bge-reranker-v2-m3"
        )
        return CrossEncoderReranker(
            model_name=model_name,
            device=str(getattr(self.config, "trace_cross_encoder_device", "auto") or "auto"),
            batch_size=int(getattr(self.config, "trace_cross_encoder_batch_size", 16) or 16),
            max_length=int(getattr(self.config, "trace_cross_encoder_max_length", 512) or 512),
            trust_remote_code=bool(getattr(self.config, "trace_cross_encoder_trust_remote_code", False)),
        )


    @property
    def retrieval_reranker(self) -> CrossEncoderReranker:
        return self.cross_encoder_reranker

    def _next_hop_retrieve_k(self) -> int:
        final_k = max(1, int(self.config.trace_extra_docs_per_query or 1))
        if self.retrieval_reranker is None:
            return final_k
        multiplier = max(1, int(getattr(self.config, "trace_cross_encoder_candidate_multiplier", 5) or 5))
        return final_k * multiplier

    @staticmethod
    def _scores_to_list(scores: Any) -> list[float] | None:
        if scores is None:
            return None
        if hasattr(scores, "tolist"):
            return [float(score) for score in scores.tolist()]
        return [float(score) for score in scores]

    def _rerank_next_hop_solutions(self, extra_results: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
        if self.retrieval_reranker is None:
            return extra_results

        final_k = max(1, int(self.config.trace_extra_docs_per_query or 1))
        reranked_results = []
        for next_hop_query, solution in extra_results:
            candidate_docs = list(solution.docs)
            original_scores = self._scores_to_list(getattr(solution, "doc_scores", None))
            reranked_docs, rerank_scores = self.retrieval_reranker.rerank(
                query=next_hop_query,
                docs=candidate_docs,
                top_k=final_k,
            )
            solution.docs = reranked_docs
            solution.doc_scores = np.asarray(rerank_scores, dtype=np.float32)
            solution.trace_cross_encoder_rerank = {
                "enabled": True,
                "type": ("cross_encoder"),
                "model": (getattr(self.config, "trace_cross_encoder_model", "BAAI/bge-reranker-v2-m3")),
                "candidate_count": len(candidate_docs),
                "final_count": len(reranked_docs),
                "original_doc_titles": [self.doc_title(doc) for doc in candidate_docs],
                "original_doc_scores": original_scores,
                "reranked_doc_titles": [self.doc_title(doc) for doc in reranked_docs],
                "rerank_scores": rerank_scores,
            }
            reranked_results.append((next_hop_query, solution))
        return reranked_results

    def _rerank_initial_solutions(self, queries: list[Any]) -> list[Any]:
        """Apply the TRACE cross-encoder to round-0 retrieval before state reading."""
        if self.retrieval_reranker is None:
            return queries

        for query_solution in tqdm(queries, desc="TRACE Initial Cross-Encoder Rerank"):
            if hasattr(query_solution, "trace_initial_cross_encoder_rerank"):
                continue
            original_docs = list(query_solution.docs)
            if not original_docs:
                continue

            candidate_top_k = max(
                1,
                int(getattr(self.config, "trace_initial_cross_encoder_candidate_top_k", 20) or 20),
            )
            final_top_k = max(
                1,
                int(getattr(self.config, "trace_initial_cross_encoder_final_top_k", 5) or 5),
            )
            candidate_docs = original_docs[:candidate_top_k]
            original_scores = self._scores_to_list(getattr(query_solution, "doc_scores", None))
            candidate_scores = original_scores[: len(candidate_docs)] if original_scores else None
            reranked_docs, rerank_scores = self.retrieval_reranker.rerank(
                query=query_solution.question,
                docs=candidate_docs,
                top_k=min(final_top_k, len(candidate_docs)),
            )
            query_solution.docs = reranked_docs
            query_solution.doc_scores = np.asarray(rerank_scores, dtype=np.float32)
            query_solution.trace_initial_cross_encoder_rerank = {
                "enabled": True,
                "type": ("cross_encoder"),
                "model": (getattr(self.config, "trace_cross_encoder_model", "BAAI/bge-reranker-v2-m3")),
                "original_count": len(original_docs),
                "candidate_count": len(candidate_docs),
                "final_count": len(reranked_docs),
                "original_doc_titles": [self.doc_title(doc) for doc in candidate_docs],
                "original_doc_scores": candidate_scores,
                "reranked_doc_titles": [self.doc_title(doc) for doc in reranked_docs],
                "rerank_scores": rerank_scores,
            }
        return queries

    def _retrieve_next_hop_queries(self, next_hop_queries: list[str]) -> list[Any]:
        return self.retrieve_fn(
            queries=next_hop_queries,
            num_to_retrieve=self._next_hop_retrieve_k(),
            parallel_workers=self.config.retrieval_parallel_workers,
        )

    @staticmethod
    def doc_title(doc: str) -> str:
        return doc.split("\n", 1)[0].strip()

    @staticmethod
    def _dedupe_docs(docs: list[str]) -> list[str]:
        seen_docs = set()
        deduped = []
        for doc in docs:
            doc_key = re.sub(r"\s+", " ", doc).strip().lower()
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)
            deduped.append(doc)
        return deduped

    @staticmethod
    def _doc_token_set(doc: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", doc.lower()))

    @classmethod
    def _are_docs_highly_similar(cls, left: str, right: str) -> bool:
        left_tokens = cls._doc_token_set(left)
        right_tokens = cls._doc_token_set(right)
        if not left_tokens or not right_tokens:
            return False

        overlap = len(left_tokens & right_tokens)
        smaller_size = min(len(left_tokens), len(right_tokens))
        return overlap / smaller_size >= 0.85

    @classmethod
    def _dedupe_docs_by_title_similarity(cls, docs: list[str]) -> list[str]:
        seen_docs = set()
        docs_by_title = defaultdict(list)
        deduped = []
        for doc in docs:
            title_key = re.sub(r"\W+", " ", cls.doc_title(doc).lower()).strip()
            doc_key = re.sub(r"\s+", " ", doc).strip().lower()
            if doc_key in seen_docs:
                continue
            if title_key:
                same_title_docs = docs_by_title[title_key]
                if any(cls._are_docs_highly_similar(doc, kept_doc) for kept_doc in same_title_docs):
                    continue
                same_title_docs.append(doc)
            seen_docs.add(doc_key)
            deduped.append(doc)
        return deduped

    @staticmethod
    def _round_robin_doc_groups(doc_groups: list[list[str]]) -> list[str]:
        interleaved = []
        max_len = max((len(group) for group in doc_groups), default=0)
        for rank in range(max_len):
            for group in doc_groups:
                if rank < len(group):
                    interleaved.append(group[rank])
        return interleaved

    @staticmethod
    def _docs_signature(docs: list[str]) -> tuple[str, ...]:
        return tuple(re.sub(r"\s+", " ", doc).strip().lower() for doc in docs)

    def _state_reader_messages(
        self,
        question: str,
        docs: list[str],
        verified_facts: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, str]]:
        context = ""
        for idx, doc in enumerate(docs, start=1):
            context += f"[Doc {idx}]\nWikipedia Title: {doc}\n\n"

        memory_label = "Verified facts from previous rounds"
        memory_context = "None\n"
        if verified_facts:
            facts_context = ""
            for idx, fact in enumerate(verified_facts, start=1):
                facts_context += (
                    f"[Verified fact {idx}]\n"
                    f"Atomic question: {fact.get('atomic_question', '')}\n"
                    f"Answer: {fact.get('answer', '')}\n"
                    f"Evidence: {fact.get('evidence', '')}\n"
                    f"Reasoning: {fact.get('reasoning', '')}\n\n"
                )
            memory_context = facts_context

        memory_source = "current documents and verified facts"
        system = (
            "You help with multi-hop question answering by decomposing the original question into "
            "atomic questions and answering only the atomic questions supported by the provided evidence. "
            f"Use only the {memory_source}. Do not use outside knowledge."
        )
        next_hop_instructions = """After the atomic questions, list only the missing information that still needs retrieval.
Use this format:

Needed atomic question: <question that still needs evidence>
Search query: <short entity-focused query>

If no more retrieval is needed, write:
No further search needed."""
        query_rule = f"- Generate at most {self.config.trace_max_next_hop_queries} search queries total."

        evidence_memory_instruction = """If a verified fact supports the answer, use:
Evidence: Verified fact <N>"""
        unsupported_source = "current document or verified fact"
        entity_rule = "- Use verified facts to instantiate entities in later atomic questions."

        user = f"""Question:
{question}

{memory_label}:
{memory_context}

Current retrieved documents:
{context}

Task:
Break the original question into atomic questions that are useful for answering it.
For each atomic question, answer it only if the {memory_source} support an answer.
If not supported, mark it Unknown.

Use this format for each atomic question:

Atomic question: <atomic question>
Evidence: Doc <N>, "<exact quote copied from one current document>"
Reasoning: <explain how the evidence supports the answer>
Answer: <answer based only on the evidence>
Confidence: <number from 0.00 to 1.00>

{evidence_memory_instruction}

If no {unsupported_source} supports the answer, use:
Evidence: None
Reasoning: The available evidence does not answer this atomic question.
Answer: Unknown
Confidence: 0.00

{next_hop_instructions}

Rules:
- Do not output JSON.
- Do not output used_doc_ids or global state.
- Do not number the atomic-question blocks.
- Evidence quotes from documents must be copied exactly from one of Doc 1 through Doc {len(docs)}.
- If a quote is only related but does not answer the atomic question, answer Unknown.
{entity_rule}
{query_rule}
"""
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _extract_state_json(text: str) -> dict[str, Any]:
        text = text.strip()
        match = re.search(r"<STATE_JSON>\s*(\{.*?\})\s*</STATE_JSON>", text, flags=re.DOTALL)
        if match:
            json_text = match.group(1)
        else:
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object, got {type(parsed)}")
                return parsed
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", text, flags=re.DOTALL)
                if not match:
                    raise
                json_text = match.group(0)

        parsed = json.loads(json_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object, got {type(parsed)}")
        return parsed

    @staticmethod
    def _normalize_text_for_match(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    @classmethod
    def _quote_in_doc(cls, quote: str, doc: str) -> bool:
        normalized_quote = cls._normalize_text_for_match(quote)
        if not normalized_quote:
            return False
        return normalized_quote in cls._normalize_text_for_match(doc)

    @classmethod
    def _answer_supported_by_quote(cls, answer: str, quote: str) -> bool:
        normalized_answer = cls._normalize_text_for_match(answer)
        normalized_quote = cls._normalize_text_for_match(quote)
        if not normalized_answer or normalized_answer == "unknown":
            return False
        if normalized_answer in normalized_quote:
            return True

        def normalize_for_char_ngrams(text: str) -> str:
            text = re.sub(r"[^a-z0-9]+", " ", text.lower())
            return re.sub(r"\s+", " ", text).strip()

        def char_ngrams(text: str, n: int = 3) -> set[str]:
            text = normalize_for_char_ngrams(text)
            if not text:
                return set()
            if len(text) <= n:
                return {text}
            return {text[idx : idx + n] for idx in range(len(text) - n + 1)}

        answer_grams = char_ngrams(answer)
        if not answer_grams:
            return False
        quote_grams = char_ngrams(quote)
        return len(answer_grams & quote_grams) / len(answer_grams) >= 0.75

    @staticmethod
    def _extract_labeled_value(block: str, label: str, next_labels: list[str]) -> str:
        pattern = rf"^(?:\d+\.\s*)?{re.escape(label)}:\s*"
        match = re.search(pattern, block, flags=re.MULTILINE)
        if not match:
            return ""
        start = match.end()
        end = len(block)
        for next_label in next_labels:
            next_match = re.search(
                rf"^(?:\d+\.\s*)?{re.escape(next_label)}:\s*",
                block[start:],
                flags=re.MULTILINE,
            )
            if next_match:
                end = min(end, start + next_match.start())
        return block[start:end].strip()

    def _parse_atomic_state_response(
        self,
        *,
        text: str,
        docs: list[str],
        previous_verified_facts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        atomic_facts = []
        unanswered_atomic_questions = []
        used_doc_ids = []
        seen_doc_ids = set()

        atomic_text = re.split(
            r"^(?:\d+\.\s*)?Needed atomic question:|^No further search needed\.",
            text,
            maxsplit=1,
            flags=re.MULTILINE,
        )[0]
        raw_blocks = re.split(
            r"(?=^(?:\d+\.\s*)?Atomic question:\s*)",
            atomic_text,
            flags=re.MULTILINE,
        )
        for raw_block in raw_blocks:
            block = raw_block.strip()
            if not re.match(r"^(?:\d+\.\s*)?Atomic question:", block):
                continue

            atomic_question = self._extract_labeled_value(
                block,
                "Atomic question",
                ["Evidence", "Reasoning", "Answer", "Confidence"],
            )
            evidence = self._extract_labeled_value(
                block,
                "Evidence",
                ["Reasoning", "Answer", "Confidence", "Atomic question"],
            )
            reasoning = self._extract_labeled_value(
                block,
                "Reasoning",
                ["Answer", "Confidence", "Atomic question"],
            )
            answer = self._extract_labeled_value(
                block,
                "Answer",
                ["Confidence", "Atomic question"],
            )
            confidence_text = self._extract_labeled_value(
                block,
                "Confidence",
                ["Atomic question"],
            )
            try:
                confidence = float(re.search(r"0(?:\.\d+)?|1(?:\.0+)?", confidence_text).group(0))
            except Exception:
                confidence = 0.0

            evidence_status = "unsupported"
            evidence_doc_id = None
            evidence_quote = None
            evidence_fact_id = None

            doc_match = re.match(
                r"Doc\s+(\d+)\s*[:,]\s*[\"'“](.*?)[\"'”]\s*\.?$",
                evidence,
                flags=re.DOTALL,
            )
            verified_match = re.match(r"Verified fact\s+(\d+)\s*$", evidence, flags=re.IGNORECASE)
            if evidence.strip().lower() == "none" or answer.strip().lower() == "unknown":
                evidence_status = "none"
            elif doc_match:
                doc_id = int(doc_match.group(1))
                quote = doc_match.group(2).strip()
                if (
                    1 <= doc_id <= len(docs)
                    and self._quote_in_doc(quote, docs[doc_id - 1])
                    and self._answer_supported_by_quote(answer, quote)
                ):
                    evidence_status = "supported"
                    evidence_doc_id = doc_id
                    evidence_quote = quote
                    if doc_id not in seen_doc_ids:
                        seen_doc_ids.add(doc_id)
                        used_doc_ids.append(doc_id)
            elif verified_match:
                fact_id = int(verified_match.group(1))
                if 1 <= fact_id <= len(previous_verified_facts):
                    evidence_status = "supported"
                    evidence_fact_id = fact_id

            fact = {
                "atomic_question": atomic_question,
                "evidence": evidence,
                "reasoning": reasoning,
                "answer": answer,
                "confidence": confidence,
                "evidence_status": evidence_status,
                "evidence_doc_id": evidence_doc_id,
                "evidence_quote": evidence_quote,
                "evidence_fact_id": evidence_fact_id,
            }
            if evidence_status == "supported" and confidence >= 0.70 and answer.strip().lower() != "unknown":
                atomic_facts.append(fact)
            else:
                unanswered_atomic_questions.append(
                    {
                        "atomic_question": atomic_question,
                        "answer": answer,
                        "confidence": confidence,
                        "evidence": evidence,
                        "evidence_status": evidence_status,
                    }
                )

        raw_queries = re.findall(r"^(?:\d+\.\s*)?Search query:\s*(.+)$", text, flags=re.MULTILINE)
        raw_needed_questions = re.findall(
            r"^(?:\d+\.\s*)?Needed atomic question:\s*(.+)$",
            text,
            flags=re.MULTILINE,
        )
        needed_search_queries = []
        seen_queries = set()
        candidate_queries = raw_queries if raw_queries else raw_needed_questions
        for query in candidate_queries:
            query = self._normalize_next_hop_query(query)
            key = query.lower()
            if not query or key in seen_queries:
                continue
            seen_queries.add(key)
            needed_search_queries.append(query)
            if len(needed_search_queries) >= self.config.trace_max_next_hop_queries:
                break

        state = {
            "protocol": "atomic_evidence_first",
            "next_hop_query_policy": (
                "atomic_search_query"
            ),
            "sufficient": not needed_search_queries and not unanswered_atomic_questions,
            "atomic_facts": atomic_facts,
            "unanswered_atomic_questions": unanswered_atomic_questions,
            "needed_atomic_questions": raw_needed_questions,
            "needed_search_queries": needed_search_queries,
            "previous_verified_facts": previous_verified_facts,
            # Compatibility fields for downstream diagnostics/scripts.
            "used_doc_ids": used_doc_ids,
            "reasoning_units": [],
            "global_missing_evidence": [
                {"need": question, "query": question}
                for question in raw_needed_questions
            ],
            "next_hop_queries": needed_search_queries,
        }
        return state

    @staticmethod
    def _normalize_next_hop_query(query: Any) -> str:
        query = re.sub(r"\s+", " ", str(query)).strip()
        query = query.strip(" \t\r\n\"'`“”‘’")
        query = re.sub(r"\s+", " ", query).strip()
        normalized = query.lower().strip(" .,:;!?")
        invalid_queries = {
            "",
            "none",
            "null",
            "nil",
            "n/a",
            "na",
            "not applicable",
            "no search needed",
            "no further search needed",
            "no more search needed",
            "no additional search needed",
            "no retrieval needed",
            "no further retrieval needed",
            "no more retrieval needed",
            "no additional retrieval needed",
            "none needed",
        }
        if normalized in invalid_queries:
            return ""
        return query

    def _collect_queries(self, state: dict[str, Any]) -> list[str]:
        if state.get("protocol") == "atomic_evidence_first":
            raw_queries = list(state.get("needed_search_queries", []) or [])
            if not raw_queries:
                raw_queries = [
                    item.get("atomic_question", "")
                    for item in state.get("unanswered_atomic_questions", []) or []
                    if isinstance(item, dict)
                ]
            queries = []
            seen = set()
            for query in raw_queries:
                query = self._normalize_next_hop_query(query)
                key = query.lower()
                if not query or key in seen:
                    continue
                seen.add(key)
                queries.append(query)
                if len(queries) >= self.config.trace_max_next_hop_queries:
                    break
            return queries

        raw_queries = []

        for item in state.get("next_hop_queries", []) or []:
            if isinstance(item, str):
                raw_queries.append(item)
            elif isinstance(item, dict) and item.get("query"):
                raw_queries.append(str(item["query"]))

        for unit in state.get("reasoning_units", []) or []:
            if not isinstance(unit, dict):
                continue
            for item in unit.get("missing_evidence", []) or []:
                if isinstance(item, dict) and item.get("query"):
                    raw_queries.append(str(item["query"]))

        for item in state.get("global_missing_evidence", []) or []:
            if isinstance(item, dict) and item.get("query"):
                raw_queries.append(str(item["query"]))

        queries = []
        seen = set()
        for query in raw_queries:
            query = self._normalize_next_hop_query(query)
            key = query.lower()
            if not query or key in seen:
                continue
            seen.add(key)
            queries.append(query)
            if len(queries) >= self.config.trace_max_next_hop_queries:
                break
        return queries

    def _should_expand(self, state: dict[str, Any]) -> bool:
        if state.get("protocol") == "atomic_evidence_first":
            if not self.config.trace_expand_when_insufficient_only:
                return True
            return bool(
                state.get("needed_search_queries")
                or state.get("unanswered_atomic_questions")
            )

        if not self.config.trace_expand_when_insufficient_only:
            return True

        reasoning_units = state.get("reasoning_units", []) or []
        has_incomplete_unit = any(
            not isinstance(unit, dict) or unit.get("status") != "complete"
            for unit in reasoning_units
        )
        has_missing_evidence = any(
            isinstance(unit, dict) and bool(unit.get("missing_evidence"))
            for unit in reasoning_units
        )
        has_global_missing_evidence = bool(state.get("global_missing_evidence"))
        has_unresolved_evidence = has_incomplete_unit or has_missing_evidence or has_global_missing_evidence

        if state.get("sufficient") is True and not has_unresolved_evidence:
            return False

        return (
            state.get("sufficient") is not True
            or has_unresolved_evidence
        )

    @staticmethod
    def _collect_used_doc_ids(state: dict[str, Any], max_doc_id: int) -> list[int]:
        if state.get("protocol") == "atomic_evidence_first":
            raw_ids = []
            for fact in state.get("atomic_facts", []) or []:
                if isinstance(fact, dict):
                    raw_ids.append(fact.get("evidence_doc_id"))
            used_doc_ids = []
            seen = set()
            for value in raw_ids:
                try:
                    doc_id = int(value)
                except (TypeError, ValueError):
                    continue
                if 1 <= doc_id <= max_doc_id and doc_id not in seen:
                    seen.add(doc_id)
                    used_doc_ids.append(doc_id)
            return used_doc_ids

        raw_ids = []

        def add_ids(values):
            if not isinstance(values, list):
                return
            for value in values:
                try:
                    doc_id = int(value)
                except (TypeError, ValueError):
                    continue
                if 1 <= doc_id <= max_doc_id:
                    raw_ids.append(doc_id)

        add_ids(state.get("used_doc_ids"))
        for unit in state.get("reasoning_units", []) or []:
            if not isinstance(unit, dict):
                continue
            add_ids(unit.get("used_doc_ids"))
            for fact in unit.get("supported_facts", []) or []:
                if isinstance(fact, dict):
                    add_ids([fact.get("supporting_doc_id")])

        used_doc_ids = []
        seen = set()
        for doc_id in raw_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            used_doc_ids.append(doc_id)
        return used_doc_ids

    def _select_final_docs(
        self,
        *,
        original_docs: list[str],
        extra_doc_groups: list[list[str]],
        used_doc_ids: list[int],
        verified_doc_texts: list[str] | None = None,
    ) -> list[str]:
        if used_doc_ids:
            used_original_docs = [original_docs[doc_id - 1] for doc_id in used_doc_ids]
        else:
            fallback_keep = max(0, self.config.trace_keep_if_used_doc_ids_empty)
            used_original_docs = original_docs[:fallback_keep]

        used_doc_id_set = set(used_doc_ids)
        unused_original_docs = [
            doc for idx, doc in enumerate(original_docs, start=1)
            if idx not in used_doc_id_set
        ]
        extra_docs = self._round_robin_doc_groups(extra_doc_groups)
        verified_doc_texts = verified_doc_texts or []
        final_docs = self._dedupe_docs_by_title_similarity(
            verified_doc_texts + used_original_docs + extra_docs + unused_original_docs
        )
        return final_docs[:self.config.trace_final_doc_budget]


    @staticmethod
    def _merge_verified_atomic_facts(
        previous_facts: list[dict[str, Any]],
        new_facts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged = list(previous_facts)
        seen = {
            (
                re.sub(r"\s+", " ", str(fact.get("atomic_question", "")).strip().lower()),
                re.sub(r"\s+", " ", str(fact.get("answer", "")).strip().lower()),
                re.sub(r"\s+", " ", str(fact.get("evidence_quote", "")).strip().lower()),
                str(fact.get("evidence_fact_id") or ""),
            )
            for fact in merged
        }
        for fact in new_facts:
            key = (
                re.sub(r"\s+", " ", str(fact.get("atomic_question", "")).strip().lower()),
                re.sub(r"\s+", " ", str(fact.get("answer", "")).strip().lower()),
                re.sub(r"\s+", " ", str(fact.get("evidence_quote", "")).strip().lower()),
                str(fact.get("evidence_fact_id") or ""),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(fact)
        return merged

    def _memory_policy(self) -> str:
        return (
            "structured_verified_facts"
        )


    def _read_state(self, query_solution: Any) -> dict[str, Any]:
        state_top_k = self.config.trace_state_top_k
        original_docs = list(query_solution.docs)
        state_docs = original_docs[:state_top_k]
        previous_verified_facts = (
            list(getattr(query_solution, "trace_verified_atomic_facts", []) or [])
        )
        state_messages = self._state_reader_messages(
            query_solution.question,
            state_docs,
            previous_verified_facts,
        )
        state_response, state_metadata, state_cache_hit = self.llm_model.infer(
            state_messages,
            _log_context={"stage": "trace_context_repair_state_reader"},
        )
        state = self._parse_atomic_state_response(
            text=state_response,
            docs=state_docs,
            previous_verified_facts=previous_verified_facts,
        )
        new_verified_facts = []
        for fact in state.get("atomic_facts", []) or []:
            enriched_fact = dict(fact)
            doc_id = enriched_fact.get("evidence_doc_id")
            if isinstance(doc_id, int) and 1 <= doc_id <= len(state_docs):
                enriched_fact["evidence_doc_title"] = self.doc_title(state_docs[doc_id - 1])
                enriched_fact["evidence_doc_text"] = state_docs[doc_id - 1]
            new_verified_facts.append(enriched_fact)
        verified_facts = self._merge_verified_atomic_facts(previous_verified_facts, new_verified_facts)
        query_solution.trace_verified_atomic_facts = verified_facts
        state["verified_facts"] = verified_facts
        state["memory_policy"] = self._memory_policy()
        should_expand = self._should_expand(state)
        next_hop_queries = self._collect_queries(state) if should_expand else []
        used_doc_ids = self._collect_used_doc_ids(state, len(state_docs))

        return {
            "state": state,
            "state_raw_response": state_response,
            "state_metadata": state_metadata,
            "state_cache_hit": state_cache_hit,
            "should_expand": should_expand,
            "used_doc_ids": used_doc_ids,
            "next_hop_queries": next_hop_queries,
            "verified_facts": verified_facts,
            "verified_doc_texts": [
                fact["evidence_doc_text"]
                for fact in verified_facts
                if isinstance(fact, dict) and fact.get("evidence_doc_text")
            ],
        }

    def _fallback_state_result(self, query_solution: Any, error: dict[str, Any]) -> dict[str, Any]:
        return {
            "state": {
                "sufficient": False,
                "used_doc_ids": [],
                "reasoning_units": [],
                "global_missing_evidence": [],
                "next_hop_queries": [],
                "fallback_reason": "state_reader_failed_after_retry",
            },
            "state_raw_response": None,
            "state_metadata": {
                "fallback": True,
                "error_type": error.get("error_type"),
                "error": error.get("error"),
            },
            "state_cache_hit": False,
            "should_expand": False,
            "used_doc_ids": [],
            "next_hop_queries": [],
            "state_reader_fallback": True,
            "state_reader_error": error,
        }

    def _build_retrieval_logs(self, extra_results: list[tuple[str, Any]]) -> tuple[list[list[str]], list[dict[str, Any]]]:
        extra_docs_per_query = self.config.trace_extra_docs_per_query
        extra_doc_groups = []
        retrieval_logs = []
        for next_hop_query, solution in extra_results:
            docs = list(solution.docs)[:extra_docs_per_query]
            extra_doc_groups.append(docs)
            retrieval_logs.append(
                {
                    "query": next_hop_query,
                    "doc_titles": [self.doc_title(doc) for doc in docs],
                    "docs": docs,
                    "doc_scores": solution.doc_scores.tolist() if solution.doc_scores is not None else None,
                    "cross_encoder_rerank": getattr(solution, "trace_cross_encoder_rerank", None),
                }
            )
        return extra_doc_groups, retrieval_logs

    def _select_docs_for_state_result(
        self,
        *,
        original_docs: list[str],
        state_result: dict[str, Any],
        extra_doc_groups: list[list[str]],
    ) -> list[str]:
        state_top_k = self.config.trace_state_top_k

        should_expand = state_result["should_expand"]
        used_doc_ids = state_result["used_doc_ids"]
        verified_doc_texts = state_result.get("verified_doc_texts") or []

        if should_expand and extra_doc_groups:
            return self._select_final_docs(
                original_docs=original_docs[:state_top_k],
                extra_doc_groups=extra_doc_groups,
                used_doc_ids=used_doc_ids,
                verified_doc_texts=verified_doc_texts,
            )
        return self._dedupe_docs_by_title_similarity(
            verified_doc_texts + original_docs
        )[:self.config.trace_final_doc_budget]

    def _apply_state_result(
        self,
        query_solution: Any,
        state_result: dict[str, Any],
        extra_results: list[tuple[str, Any]],
    ) -> Any:
        original_docs = list(query_solution.docs)
        should_expand = state_result["should_expand"]
        used_doc_ids = state_result["used_doc_ids"]

        extra_doc_groups, retrieval_logs = self._build_retrieval_logs(extra_results)
        final_docs = self._select_docs_for_state_result(
            original_docs=original_docs,
            state_result=state_result,
            extra_doc_groups=extra_doc_groups,
        )

        query_solution.trace_metadata = {
            "method": "trace",
            "context_update_policy": (
                "budget_neutral_replacement"
            ),
            "next_hop_query_policy": (
                "atomic_search_query"
            ),
            "memory_policy": self._memory_policy(),
            "state": state_result["state"],
            "state_raw_response": state_result["state_raw_response"],
            "state_metadata": state_result["state_metadata"],
            "state_cache_hit": state_result["state_cache_hit"],
            "should_expand": should_expand,
            "used_doc_ids": used_doc_ids,
            "next_hop_queries": state_result["next_hop_queries"],
            "retrieval_logs": retrieval_logs,
            "initial_cross_encoder_rerank": getattr(
                query_solution,
                "trace_initial_cross_encoder_rerank",
                None,
            ),
            "original_doc_titles": [self.doc_title(doc) for doc in original_docs],
            "final_doc_titles": [self.doc_title(doc) for doc in final_docs],
            "state_reader_fallback": state_result.get("state_reader_fallback", False),
            "state_reader_error": state_result.get("state_reader_error"),
        }
        query_solution.docs = final_docs
        query_solution.doc_scores = None
        return query_solution

    def _apply_dynamic_round(
        self,
        query_solution: Any,
        state_result: dict[str, Any],
        extra_results: list[tuple[str, Any]],
        *,
        round_idx: int,
    ) -> tuple[dict[str, Any], str]:
        original_docs = list(query_solution.docs)
        extra_doc_groups, retrieval_logs = self._build_retrieval_logs(extra_results)
        for retrieval_log in retrieval_logs:
            retrieval_log["round"] = round_idx
        final_docs = self._select_docs_for_state_result(
            original_docs=original_docs,
            state_result=state_result,
            extra_doc_groups=extra_doc_groups,
        )

        if state_result.get("state_reader_fallback"):
            stop_reason = "state_reader_fallback"
        elif not state_result["should_expand"]:
            stop_reason = "sufficient"
        elif not state_result["next_hop_queries"]:
            stop_reason = "no_next_hop_queries"
        elif not extra_doc_groups:
            stop_reason = "no_extra_docs"
        elif self._docs_signature(final_docs) == self._docs_signature(original_docs[:len(final_docs)]):
            stop_reason = "context_unchanged"
        else:
            stop_reason = "continue"

        round_log = {
            "round": round_idx,
            "context_update_policy": (
                "budget_neutral_replacement"
            ),
            "next_hop_query_policy": (
                "atomic_search_query"
            ),
            "memory_policy": self._memory_policy(),
            "state": state_result["state"],
            "state_raw_response": state_result["state_raw_response"],
            "state_metadata": state_result["state_metadata"],
            "state_cache_hit": state_result["state_cache_hit"],
            "should_expand": state_result["should_expand"],
            "used_doc_ids": state_result["used_doc_ids"],
            "next_hop_queries": state_result["next_hop_queries"],
            "retrieval_logs": retrieval_logs,
            "input_doc_titles": [self.doc_title(doc) for doc in original_docs],
            "final_doc_titles": [self.doc_title(doc) for doc in final_docs],
            "state_reader_fallback": state_result.get("state_reader_fallback", False),
            "state_reader_error": state_result.get("state_reader_error"),
            "stop_reason": stop_reason,
        }

        query_solution.docs = final_docs
        query_solution.doc_scores = None
        return round_log, stop_reason

    def _repair_query_solutions_dynamic(self, queries: list[Any]) -> list[Any]:
        max_rounds = max(1, int(getattr(self.config, "trace_max_repair_rounds", 4) or 1))
        parallel_workers = max(1, int(getattr(self.config, "trace_parallel_workers", 1) or 1))
        stop_when_unchanged = bool(getattr(self.config, "trace_stop_when_context_unchanged", True))

        original_doc_titles = [
            [self.doc_title(doc) for doc in list(query_solution.docs)]
            for query_solution in queries
        ]
        rounds_by_query_idx: list[list[dict[str, Any]]] = [[] for _ in queries]
        active_indices = list(range(len(queries)))
        final_stop_reasons = ["max_rounds"] * len(queries)

        for round_idx in range(1, max_rounds + 1):
            if not active_indices:
                break

            logger.info(
                "Running dynamic TRACE round %s/%s for %s active queries.",
                round_idx,
                max_rounds,
                len(active_indices),
            )

            state_results_by_query_idx: dict[int, dict[str, Any]] = {}
            state_errors = {}

            if parallel_workers == 1 or len(active_indices) <= 1:
                iterator = active_indices
                for query_idx in tqdm(iterator, desc=f"Dynamic TRACE State Reading r{round_idx}"):
                    try:
                        state_results_by_query_idx[query_idx] = self._read_state(queries[query_idx])
                    except Exception as exc:
                        state_errors[query_idx] = {
                            "query_idx": query_idx,
                            "round": round_idx,
                            "question": queries[query_idx].question,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
            else:
                with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                    future_to_idx = {
                        executor.submit(self._read_state, queries[query_idx]): query_idx
                        for query_idx in active_indices
                    }
                    for future in tqdm(
                        as_completed(future_to_idx),
                        desc=f"Dynamic TRACE State Reading r{round_idx} x{parallel_workers}",
                        total=len(future_to_idx),
                    ):
                        query_idx = future_to_idx[future]
                        try:
                            state_results_by_query_idx[query_idx] = future.result()
                        except Exception as exc:
                            state_errors[query_idx] = {
                                "query_idx": query_idx,
                                "round": round_idx,
                                "question": queries[query_idx].question,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }

            self.state_reader_errors.update(state_errors)
            unresolved_errors = {}
            if state_errors:
                logger.warning(
                    "Retrying %s failed dynamic TRACE state-reader samples serially for round %s.",
                    len(state_errors),
                    round_idx,
                )
                for query_idx in tqdm(sorted(state_errors), desc=f"Retrying Dynamic TRACE r{round_idx}"):
                    try:
                        state_results_by_query_idx[query_idx] = self._read_state(queries[query_idx])
                    except Exception as exc:
                        unresolved_errors[query_idx] = {
                            "query_idx": query_idx,
                            "round": round_idx,
                            "question": queries[query_idx].question,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                self.state_reader_unresolved_errors.update(unresolved_errors)
                for query_idx, error in unresolved_errors.items():
                    state_results_by_query_idx[query_idx] = self._fallback_state_result(queries[query_idx], error)

            next_hop_queries = []
            next_hop_owners = []
            for query_idx in active_indices:
                for next_hop_query in state_results_by_query_idx[query_idx]["next_hop_queries"]:
                    next_hop_owners.append(query_idx)
                    next_hop_queries.append(next_hop_query)

            extra_results_by_query_idx = defaultdict(list)
            if next_hop_queries:
                logger.info(
                    "Retrieving %s dynamic TRACE next-hop queries for round %s.",
                    len(next_hop_queries),
                    round_idx,
                )
                extra_solutions = self._retrieve_next_hop_queries(next_hop_queries)
                extra_results = self._rerank_next_hop_solutions(
                    list(zip(next_hop_queries, extra_solutions))
                )
                for owner_idx, (next_hop_query, solution) in zip(next_hop_owners, extra_results):
                    extra_results_by_query_idx[owner_idx].append((next_hop_query, solution))

            next_active_indices = []
            for query_idx in tqdm(active_indices, desc=f"Dynamic TRACE Apply r{round_idx}"):
                round_log, stop_reason = self._apply_dynamic_round(
                    queries[query_idx],
                    state_results_by_query_idx[query_idx],
                    extra_results_by_query_idx.get(query_idx, []),
                    round_idx=round_idx,
                )
                rounds_by_query_idx[query_idx].append(round_log)

                should_continue = stop_reason == "continue" and round_idx < max_rounds
                if stop_reason == "context_unchanged" and not stop_when_unchanged and round_idx < max_rounds:
                    should_continue = True
                if should_continue:
                    next_active_indices.append(query_idx)
                else:
                    if stop_reason == "continue" and round_idx >= max_rounds:
                        final_stop_reasons[query_idx] = "max_rounds"
                    else:
                        final_stop_reasons[query_idx] = stop_reason

            active_indices = next_active_indices

        for query_idx, query_solution in enumerate(queries):
            rounds = rounds_by_query_idx[query_idx]
            final_round = rounds[-1] if rounds else {}
            final_retrieval_logs = []
            for round_log in rounds:
                final_retrieval_logs.extend(round_log.get("retrieval_logs", []) or [])

            query_solution.trace_metadata = {
                "method": "trace",
                "context_update_policy": (
                    "budget_neutral_replacement"
                ),
                "next_hop_query_policy": (
                    "atomic_search_query"
                ),
                "memory_policy": self._memory_policy(),
                "dynamic_repair": True,
                "max_repair_rounds": max_rounds,
                "num_repair_rounds": len(rounds),
                "stop_reason": final_stop_reasons[query_idx],
                "rounds": rounds,
                "state": final_round.get("state"),
                "state_raw_response": final_round.get("state_raw_response"),
                "state_metadata": final_round.get("state_metadata"),
                "state_cache_hit": final_round.get("state_cache_hit"),
                "should_expand": final_round.get("should_expand"),
                "used_doc_ids": final_round.get("used_doc_ids"),
                "next_hop_queries": final_round.get("next_hop_queries"),
                "retrieval_logs": final_retrieval_logs,
                "initial_cross_encoder_rerank": getattr(
                    query_solution,
                    "trace_initial_cross_encoder_rerank",
                    None,
                ),
                "original_doc_titles": original_doc_titles[query_idx],
                "final_doc_titles": [self.doc_title(doc) for doc in list(query_solution.docs)],
                "state_reader_fallback": final_round.get("state_reader_fallback", False),
                "state_reader_error": final_round.get("state_reader_error"),
            }

        return queries

    def repair_query_solutions(self, queries: list[Any]) -> list[Any]:
        configured_rounds = getattr(self.config, "trace_max_repair_rounds", 4)
        max_rounds = 4 if configured_rounds is None else int(configured_rounds)
        if max_rounds < 1:
            raise ValueError("trace_max_repair_rounds must be positive")
        queries = self._rerank_initial_solutions(queries)
        if max_rounds > 1:
            return self._repair_query_solutions_dynamic(queries)

        parallel_workers = max(1, int(getattr(self.config, "trace_parallel_workers", 1) or 1))

        if parallel_workers == 1 or len(queries) <= 1:
            expanded_queries = []
            for query_solution in tqdm(queries, desc="TRACE Context Repair"):
                try:
                    state_result = self._read_state(query_solution)
                except Exception as exc:
                    query_idx = len(expanded_queries)
                    error = {
                        "query_idx": query_idx,
                        "question": query_solution.question,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    self.state_reader_errors[query_idx] = error
                    self.state_reader_unresolved_errors[query_idx] = error
                    logger.warning(
                        "Falling back to original context for TRACE state-reader failure at query_idx=%s: %s",
                        query_idx,
                        error["error"],
                    )
                    state_result = self._fallback_state_result(query_solution, error)
                next_hop_queries = state_result["next_hop_queries"]
                extra_results = []
                if next_hop_queries:
                    extra_solutions = self._retrieve_next_hop_queries(next_hop_queries)
                    extra_results = self._rerank_next_hop_solutions(
                        list(zip(next_hop_queries, extra_solutions))
                    )

                expanded_queries.append(self._apply_state_result(query_solution, state_result, extra_results))

            return expanded_queries

        logger.info(f"Running TRACE context repair with {parallel_workers} parallel workers.")

        state_results = [None] * len(queries)
        state_errors = {}
        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            future_to_idx = {
                executor.submit(self._read_state, query_solution): query_idx
                for query_idx, query_solution in enumerate(queries)
            }
            for future in tqdm(
                as_completed(future_to_idx),
                desc=f"TRACE State Reading x{parallel_workers}",
                total=len(queries),
            ):
                query_idx = future_to_idx[future]
                try:
                    state_results[query_idx] = future.result()
                except Exception as exc:
                    state_errors[query_idx] = {
                        "query_idx": query_idx,
                        "question": queries[query_idx].question,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }

        self.state_reader_errors = state_errors
        if state_errors:
            logger.warning(f"Retrying {len(state_errors)} failed TRACE state-reader samples serially.")
            unresolved_errors = {}
            for query_idx in tqdm(sorted(state_errors), desc="Retrying TRACE State Reading"):
                try:
                    state_results[query_idx] = self._read_state(queries[query_idx])
                except Exception as exc:
                    unresolved_errors[query_idx] = {
                        "query_idx": query_idx,
                        "question": queries[query_idx].question,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }

            self.state_reader_unresolved_errors = unresolved_errors
            if unresolved_errors:
                failed_indices = list(unresolved_errors.keys())
                logger.warning(
                    "Falling back to original context for %s TRACE state-reader samples after serial retry: %s",
                    len(unresolved_errors),
                    failed_indices[:20],
                )
                for query_idx, error in unresolved_errors.items():
                    state_results[query_idx] = self._fallback_state_result(queries[query_idx], error)
        else:
            self.state_reader_unresolved_errors = {}

        next_hop_queries = []
        next_hop_owners = []
        for query_idx, state_result in enumerate(state_results):
            for next_hop_query in state_result["next_hop_queries"]:
                next_hop_owners.append(query_idx)
                next_hop_queries.append(next_hop_query)

        extra_results_by_query_idx = defaultdict(list)
        if next_hop_queries:
            logger.info(f"Retrieving {len(next_hop_queries)} TRACE next-hop queries.")
            extra_solutions = self._retrieve_next_hop_queries(next_hop_queries)
            extra_results = self._rerank_next_hop_solutions(
                list(zip(next_hop_queries, extra_solutions))
            )
            for owner_idx, (next_hop_query, solution) in zip(next_hop_owners, extra_results):
                extra_results_by_query_idx[owner_idx].append((next_hop_query, solution))

        expanded_queries = []
        for query_solution in tqdm(queries, desc="TRACE Context Repair"):
            query_idx = len(expanded_queries)
            expanded_queries.append(
                self._apply_state_result(
                    query_solution,
                    state_results[query_idx],
                    extra_results_by_query_idx.get(query_idx, []),
                )
            )

        return expanded_queries
