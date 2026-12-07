from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from tqdm import tqdm

from trace_rag.evaluation.qa_eval import QAExactMatch, QAF1Score
from trace_rag.llm import _get_llm_class
from trace_rag.prompts.prompt_template_manager import PromptTemplateManager

from .core import TRACEContextRepair
from .retrievers.bm25 import BM25QuerySolution, BM25Retriever, calculate_recall_scores

logger = logging.getLogger(__name__)


class BM25RAGPipeline:
    """BM25 base retriever with TRACE repair and shared QA."""

    def __init__(self, *, global_config: Any) -> None:
        self.global_config = global_config
        self.llm_model = _get_llm_class(self.global_config)
        self.prompt_template_manager = PromptTemplateManager(
            role_mapping={"system": "system", "user": "user", "assistant": "assistant"}
        )
        self.retriever = BM25Retriever(global_config=global_config)
        self.trace_state_reader_errors: dict[int, dict[str, Any]] = {}
        self.trace_state_reader_unresolved_errors: dict[int, dict[str, Any]] = {}

    def index(self, docs: list[str]) -> None:
        self.retriever.index(docs)

    def retrieve(
        self,
        queries: list[str],
        num_to_retrieve: int | None = None,
        gold_docs: list[list[str]] | None = None,
        parallel_workers: int = 1,
    ) -> list[BM25QuerySolution] | tuple[list[BM25QuerySolution], dict[str, Any]]:
        if num_to_retrieve is None:
            num_to_retrieve = self.global_config.retrieval_top_k
        return self.retriever.retrieve_query_solutions(
            queries=queries,
            num_to_retrieve=num_to_retrieve,
            gold_docs=gold_docs,
            parallel_workers=parallel_workers,
        )

    def evaluate_retrieved_docs(
        self,
        *,
        queries: list[BM25QuerySolution],
        gold_docs: list[list[str]],
        k_list: list[int],
        log_label: str = "retrieval",
    ) -> dict[str, Any]:
        overall_retrieval_result = calculate_recall_scores(
            gold_docs=gold_docs,
            retrieved_docs=[retrieval_result.docs for retrieval_result in queries],
            k_list=k_list,
        )
        logger.info(f"Evaluation results for {log_label}: {overall_retrieval_result}")
        return overall_retrieval_result

    def trace_context_repair(self, queries: list[BM25QuerySolution]) -> list[BM25QuerySolution]:
        repairer = TRACEContextRepair(
            config=self.global_config,
            llm_model=self.llm_model,
            retrieve_fn=self.retrieve,
        )
        repaired_queries = repairer.repair_query_solutions(queries)
        self.trace_state_reader_errors = repairer.state_reader_errors
        self.trace_state_reader_unresolved_errors = repairer.state_reader_unresolved_errors
        return repaired_queries

    def rag_qa(
        self,
        queries: list[str | BM25QuerySolution],
        gold_docs: list[list[str]] | None = None,
        gold_answers: list[list[str]] | None = None,
    ):
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        overall_retrieval_result = None
        initial_retrieval_result = None

        if not isinstance(queries[0], BM25QuerySolution):
            if gold_docs is not None:
                queries, overall_retrieval_result = self.retrieve(
                    queries=queries,
                    gold_docs=gold_docs,
                    parallel_workers=self.global_config.retrieval_parallel_workers,
                )
                initial_retrieval_result = dict(overall_retrieval_result)
            else:
                queries = self.retrieve(
                    queries=queries,
                    parallel_workers=self.global_config.retrieval_parallel_workers,
                )

        queries = self.trace_context_repair(queries)
        if gold_docs is not None:
            trace_k_list = [k for k in [1, 2, 5] if k <= self.global_config.trace_final_doc_budget]
            overall_retrieval_result = self.evaluate_retrieved_docs(
                queries=queries,
                gold_docs=gold_docs,
                k_list=trace_k_list,
                log_label="bm25 trace final retrieval",
            )

        queries_solutions, all_response_message, all_metadata = self.qa(queries)

        if gold_answers is not None:
            overall_qa_em_result, _ = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max,
            )
            overall_qa_f1_result, _ = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max,
            )

            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_em_result.items()}
            logger.info(f"Evaluation results for QA: {overall_qa_results}")

            for idx, q in enumerate(queries_solutions):
                q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None:
                    q.gold_docs = gold_docs[idx]

            return (
                queries_solutions,
                all_response_message,
                all_metadata,
                overall_retrieval_result,
                overall_qa_results,
                initial_retrieval_result,
            )

        return queries_solutions, all_response_message, all_metadata

    def qa(self, queries: list[BM25QuerySolution]):
        all_qa_messages = []
        for query_solution in tqdm(queries, desc="Collecting QA prompts"):
            retrieved_passages = query_solution.docs[:self.global_config.qa_top_k]
            prompt_user = ""
            for passage in retrieved_passages:
                prompt_user += f"Wikipedia Title: {passage}\n\n"
            prompt_user += "Question: " + query_solution.question + "\nThought: "

            if self.prompt_template_manager.is_template_name_valid(name=f"rag_qa_{self.global_config.dataset}"):
                prompt_dataset_name = self.global_config.dataset
            else:
                prompt_dataset_name = "musique"
            all_qa_messages.append(
                self.prompt_template_manager.render(
                    name=f"rag_qa_{prompt_dataset_name}",
                    prompt_user=prompt_user,
                )
            )

        qa_parallel_workers = max(1, int(getattr(self.global_config, "qa_parallel_workers", 1) or 1))
        qa_parallel_workers = min(qa_parallel_workers, len(all_qa_messages)) if all_qa_messages else 1
        logger.info(f"Running QA LLM calls with {qa_parallel_workers} parallel workers.")

        if qa_parallel_workers == 1:
            all_qa_results = [
                self.llm_model.infer(qa_messages, _log_context={"stage": "qa"})
                for qa_messages in tqdm(all_qa_messages, desc="QA Reading")
            ]
        else:
            with ThreadPoolExecutor(max_workers=qa_parallel_workers) as executor:
                all_qa_results = list(
                    tqdm(
                        executor.map(
                            lambda qa_messages: self.llm_model.infer(
                                qa_messages,
                                _log_context={"stage": "qa"},
                            ),
                            all_qa_messages,
                        ),
                        total=len(all_qa_messages),
                        desc="QA Reading",
                    )
                )

        all_response_message, all_metadata, all_cache_hit = zip(*all_qa_results)
        all_response_message = list(all_response_message)
        all_metadata = list(all_metadata)
        all_cache_hit = list(all_cache_hit)

        queries_solutions = []
        for query_solution_idx, query_solution in tqdm(
            enumerate(queries),
            desc="Extraction Answers from LLM Response",
        ):
            response_content = all_response_message[query_solution_idx]
            try:
                pred_ans = response_content.split("Answer:")[1].strip()
            except Exception as exc:
                logger.warning(f"Error in parsing the answer from the raw LLM QA inference response: {str(exc)}!")
                pred_ans = response_content

            query_solution.answer = pred_ans
            query_solution.qa_metadata = {
                "prompt_messages": all_qa_messages[query_solution_idx],
                "raw_response": response_content,
                "metadata": all_metadata[query_solution_idx],
                "cache_hit": all_cache_hit[query_solution_idx],
            }
            queries_solutions.append(query_solution)

        return queries_solutions, all_response_message, all_metadata
