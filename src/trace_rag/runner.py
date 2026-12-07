"""TRACE experiment orchestration.

This module loads the prepared datasets, initializes the selected base
retriever, runs TRACE context repair and final question answering,
evaluates the predictions, and persists reproducibility artifacts. The public
command-line entry point is ``run.py``.
"""

import os
import sys
import time
import json
import random
import socket
import argparse
import logging
import traceback
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

from trace_rag.dense_rag import DenseRAGPipeline
from trace_rag.utils.misc_utils import string_to_bool
from trace_rag.config import BaseConfig
from trace_rag.bm25_rag import BM25RAGPipeline

from trace_rag.core import TRACEContextRepair

# os.environ["LOG_LEVEL"] = "DEBUG"
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Tee:
    """Mirror output to each configured stream."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except Exception:
                pass

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass


def safe_remove(path: str):
    if os.path.exists(path):
        os.remove(path)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def path_label(value: str) -> str:
    return value.replace("/", "_").replace(" ", "_")


def resolve_run_save_dir(save_dir: str, dataset_name: str) -> str:
    if save_dir == "outputs":
        return os.path.join(save_dir, dataset_name)
    return f"{save_dir}_{dataset_name}"


def resolve_index_dir(index_dir: str, dataset_name: str, llm_name: str, embedding_name: str) -> str:
    if index_dir == "outputs/indexes":
        return os.path.join(
            index_dir,
            dataset_name,
            path_label(llm_name),
            path_label(embedding_name),
        )
    return index_dir


def setup_run_logging(args, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    log_dir = os.path.join(save_dir, "run_logs")
    os.makedirs(log_dir, exist_ok=True)

    run_name = f"run_{args.dataset}_{get_timestamp()}_pid{os.getpid()}"
    log_path = os.path.join(log_dir, f"{run_name}.log")
    meta_path = os.path.join(log_dir, f"{run_name}.meta.json")

    # Replace stale files if a timestamp and process ID are reused.
    safe_remove(log_path)
    safe_remove(meta_path)

    log_fp = open(log_path, "w", encoding="utf-8", buffering=1)

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    tee_stdout = Tee(original_stdout, log_fp)
    tee_stderr = Tee(original_stderr, log_fp)

    sys.stdout = tee_stdout
    sys.stderr = tee_stderr

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    meta = {
        "run_name": run_name,
        "dataset": args.dataset,
        "retriever": args.retriever,
        "start_time": datetime.now().isoformat(),
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
        "loaded_project_modules": {
            name: {
                "path": str(Path(module.__file__).resolve()),
                "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            }
            for name, module in list(sys.modules.items())
            if name.split('.')[0] in {"trace_rag"}
            and getattr(module, "__file__", None)
            and Path(module.__file__).is_file()
        },
        "command": " ".join(sys.argv),
        "args": vars(args),
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            "HF_DATASETS_OFFLINE": os.environ.get("HF_DATASETS_OFFLINE"),
        },
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[RUN] log file   : {log_path}")
    print(f"[RUN] meta file  : {meta_path}")
    print(f"[RUN] start time : {meta['start_time']}")
    print(f"[RUN] command    : {meta['command']}")

    return log_fp, log_path, meta_path, original_stdout, original_stderr


def finalize_run_logging(
    log_fp,
    log_path: str,
    meta_path: str,
    status: str,
    start_ts: float,
    original_stdout,
    original_stderr,
    extra: dict = None,
):
    end_time = datetime.now().isoformat()
    duration_sec = round(time.time() - start_ts, 3)

    print(f"[RUN] end time   : {end_time}")
    print(f"[RUN] status     : {status}")
    print(f"[RUN] duration_s : {duration_sec}")

    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {}

    meta.update(
        {
            "end_time": end_time,
            "status": status,
            "duration_sec": duration_sec,
            "log_path": log_path,
        }
    )

    if extra is not None:
        meta["final_result"] = extra

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Stop logging before detaching the tee streams.
    logging.shutdown()

    # Restore standard streams before closing the log file.
    sys.stdout = original_stdout
    sys.stderr = original_stderr

    # Close the run log last so interpreter shutdown cannot flush into it.
    try:
        log_fp.flush()
    except Exception:
        pass
    try:
        log_fp.close()
    except Exception:
        pass


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return make_json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(make_json_safe(row), ensure_ascii=False) + "\n")


def save_query_intermediate_artifacts(
    *,
    save_dir: str,
    meta_path: str,
    dataset_name: str,
    selected_indices: List[int],
    samples: List[Dict[str, Any]],
    query_solutions,
    all_response_message: List[str],
    all_metadata: List[Dict[str, Any]],
    overall_retrieval_result: Dict[str, Any] = None,
    overall_qa_results: Dict[str, Any] = None,
    initial_retrieval_result: Dict[str, Any] = None,
) -> str:
    run_name = os.path.basename(meta_path).replace(".meta.json", "")
    artifact_dir = os.path.join(save_dir, "run_logs", "intermediate_artifacts", run_name)
    os.makedirs(artifact_dir, exist_ok=True)

    query_rows = []
    state_rows = []
    round_rows = []
    next_hop_rows = []
    qa_rows = []

    for idx, query_solution in enumerate(query_solutions):
        sample = samples[idx] if idx < len(samples) else {}
        dataset_idx = selected_indices[idx] if idx < len(selected_indices) else idx
        sample_id = sample.get("id", sample.get("_id"))
        trace_metadata = getattr(query_solution, "trace_metadata", None)
        qa_metadata = getattr(query_solution, "qa_metadata", None)

        base = {
            "idx_in_run": idx,
            "dataset_idx": dataset_idx,
            "id": sample_id,
            "question": query_solution.question,
        }

        query_rows.append(
            {
                **base,
                "sample": sample,
                "answer": query_solution.answer,
                "gold_answers": getattr(query_solution, "gold_answers", None),
                "gold_docs": getattr(query_solution, "gold_docs", None),
                "final_docs": query_solution.docs,
                "final_doc_titles": [
                    TRACEContextRepair.doc_title(doc) for doc in query_solution.docs
                ],
                "doc_scores": (
                    query_solution.doc_scores.tolist()
                    if query_solution.doc_scores is not None
                    else None
                ),
                "trace_metadata": trace_metadata,
                "qa_metadata": qa_metadata,
            }
        )

        if trace_metadata is not None and trace_metadata.get("num_repair_rounds") != 0:
            rounds = trace_metadata.get("rounds") or []
            if not rounds:
                rounds = [
                    {
                        "round": 1,
                        "context_update_policy": trace_metadata.get("context_update_policy"),
                        "next_hop_query_policy": trace_metadata.get("next_hop_query_policy"),
                        "memory_policy": trace_metadata.get("memory_policy"),
                        "state": trace_metadata.get("state"),
                        "state_raw_response": trace_metadata.get("state_raw_response"),
                        "state_metadata": trace_metadata.get("state_metadata"),
                        "state_cache_hit": trace_metadata.get("state_cache_hit"),
                        "should_expand": trace_metadata.get("should_expand"),
                        "used_doc_ids": trace_metadata.get("used_doc_ids"),
                        "next_hop_queries": trace_metadata.get("next_hop_queries"),
                        "retrieval_logs": trace_metadata.get("retrieval_logs") or [],
                        "input_doc_titles": trace_metadata.get("original_doc_titles"),
                        "final_doc_titles": trace_metadata.get("final_doc_titles"),
                        "stop_reason": trace_metadata.get("stop_reason"),
                        "state_reader_fallback": trace_metadata.get("state_reader_fallback", False),
                        "state_reader_error": trace_metadata.get("state_reader_error"),
                    }
                ]

            state_rows.append(
                {
                    **base,
                    "method": trace_metadata.get("method", "trace"),
                    "context_update_policy": trace_metadata.get("context_update_policy"),
                    "next_hop_query_policy": trace_metadata.get("next_hop_query_policy"),
                    "memory_policy": trace_metadata.get("memory_policy"),
                    "state": trace_metadata.get("state"),
                    "state_raw_response": trace_metadata.get("state_raw_response"),
                    "state_metadata": trace_metadata.get("state_metadata"),
                    "state_cache_hit": trace_metadata.get("state_cache_hit"),
                    "query_json": trace_metadata.get("query_json"),
                    "query_raw_response": trace_metadata.get("query_raw_response"),
                    "query_metadata": trace_metadata.get("query_metadata"),
                    "query_cache_hit": trace_metadata.get("query_cache_hit"),
                    "should_expand": trace_metadata.get("should_expand"),
                    "used_doc_ids": trace_metadata.get("used_doc_ids"),
                    "next_hop_queries": trace_metadata.get("next_hop_queries"),
                    "original_doc_titles": trace_metadata.get("original_doc_titles"),
                    "final_doc_titles": trace_metadata.get("final_doc_titles"),
                    "dynamic_repair": trace_metadata.get("dynamic_repair", False),
                    "max_repair_rounds": trace_metadata.get("max_repair_rounds"),
                    "num_repair_rounds": trace_metadata.get("num_repair_rounds"),
                    "stop_reason": trace_metadata.get("stop_reason"),
                    "rounds": trace_metadata.get("rounds"),
                    "state_reader_fallback": trace_metadata.get("state_reader_fallback", False),
                    "state_reader_error": trace_metadata.get("state_reader_error"),
                }
            )
            for round_idx, round_log in enumerate(rounds, start=1):
                round_number = round_log.get("round") or round_idx
                round_retrieval_logs = round_log.get("retrieval_logs") or []
                round_rows.append(
                    {
                        **base,
                        "method": trace_metadata.get("method", "trace"),
                        "context_update_policy": round_log.get(
                            "context_update_policy",
                            trace_metadata.get("context_update_policy"),
                        ),
                        "next_hop_query_policy": round_log.get(
                            "next_hop_query_policy",
                            trace_metadata.get("next_hop_query_policy"),
                        ),
                        "memory_policy": round_log.get(
                            "memory_policy",
                            trace_metadata.get("memory_policy"),
                        ),
                        "round": round_number,
                        "state": round_log.get("state"),
                        "state_raw_response": round_log.get("state_raw_response"),
                        "state_metadata": round_log.get("state_metadata"),
                        "state_cache_hit": round_log.get("state_cache_hit"),
                        "should_expand": round_log.get("should_expand"),
                        "used_doc_ids": round_log.get("used_doc_ids"),
                        "next_hop_queries": round_log.get("next_hop_queries"),
                        "retrieval_logs": round_retrieval_logs,
                        "input_doc_titles": round_log.get("input_doc_titles"),
                        "final_doc_titles": round_log.get("final_doc_titles"),
                        "stop_reason": round_log.get("stop_reason"),
                        "state_reader_fallback": round_log.get("state_reader_fallback", False),
                        "state_reader_error": round_log.get("state_reader_error"),
                    }
                )
                for hop_idx, retrieval_log in enumerate(round_retrieval_logs):
                    next_hop_rows.append(
                        {
                            **base,
                            "round": retrieval_log.get("round") or round_number,
                            "next_hop_idx": len(next_hop_rows),
                            "next_hop_idx_in_round": hop_idx,
                            "query": retrieval_log.get("query"),
                            "doc_titles": retrieval_log.get("doc_titles"),
                            "docs": retrieval_log.get("docs"),
                            "doc_scores": retrieval_log.get("doc_scores"),
                            "cross_encoder_rerank": retrieval_log.get("cross_encoder_rerank"),
                        }
                    )

        qa_rows.append(
            {
                **base,
                "answer": query_solution.answer,
                "raw_response": (
                    qa_metadata.get("raw_response")
                    if qa_metadata is not None
                    else all_response_message[idx] if idx < len(all_response_message) else None
                ),
                "metadata": (
                    qa_metadata.get("metadata")
                    if qa_metadata is not None
                    else all_metadata[idx] if idx < len(all_metadata) else None
                ),
                "cache_hit": qa_metadata.get("cache_hit") if qa_metadata is not None else None,
                "prompt_messages": qa_metadata.get("prompt_messages") if qa_metadata is not None else None,
            }
        )

    paths = {
        "query_artifacts": os.path.join(artifact_dir, "query_artifacts.jsonl"),
        "trace_state_reader": os.path.join(artifact_dir, "trace_state_reader.jsonl"),
        "trace_rounds": os.path.join(artifact_dir, "trace_rounds.jsonl"),
        "trace_next_hop_retrieval": os.path.join(artifact_dir, "trace_next_hop_retrieval.jsonl"),
        "qa_artifacts": os.path.join(artifact_dir, "qa_artifacts.jsonl"),
        "summary": os.path.join(artifact_dir, "summary.json"),
    }
    write_jsonl(paths["query_artifacts"], query_rows)
    write_jsonl(paths["trace_state_reader"], state_rows)
    write_jsonl(paths["trace_rounds"], round_rows)
    write_jsonl(paths["trace_next_hop_retrieval"], next_hop_rows)
    write_jsonl(paths["qa_artifacts"], qa_rows)

    summary = {
        "run_name": run_name,
        "dataset": dataset_name,
        "num_queries": len(query_rows),
        "num_trace_state_rows": len(state_rows),
        "num_trace_round_rows": len(round_rows),
        "num_trace_next_hop_retrieval_rows": len(next_hop_rows),
        "num_qa_rows": len(qa_rows),
        "initial_retrieval_result": initial_retrieval_result,
        "overall_retrieval_result": overall_retrieval_result,
        "overall_qa_results": overall_qa_results,
        "paths": paths,
    }
    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(make_json_safe(summary), f, ensure_ascii=False, indent=2)

    print(f"[RUN] intermediate artifacts: {artifact_dir}")
    return artifact_dir


def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    gold_docs = []
    for sample in samples:
        if 'supporting_facts' in sample:  # hotpotqa, 2wikimultihopqa
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample, "`paragraphs` should be in sample, or consider the setting not to evaluate retrieval"
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in gold_paragraphs]

        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)

    return gold_docs


def get_gold_answers(samples):
    gold_answers = []
    for sample_idx in range(len(samples)):
        gold_ans = None
        sample = samples[sample_idx]

        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample['answer'] if 'answer' in sample else sample['gold_ans']
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = set(
                [sample['obj']] + [sample['possible_answers']] + [sample['o_wiki_title']] + [sample['o_aliases']]
            )
            gold_ans = list(gold_ans)

        assert gold_ans is not None

        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]

        assert isinstance(gold_ans, list)
        gold_ans = set(gold_ans)

        if 'answer_aliases' in sample:
            gold_ans.update(sample['answer_aliases'])

        gold_answers.append(gold_ans)

    return gold_answers


def main():
    parser = argparse.ArgumentParser(
        description="Run TRACE retrieval, context repair, QA, and evaluation."
    )
    parser.add_argument('--dataset', type=str, default='musique', help='Dataset name')
    parser.add_argument(
        '--retriever',
        choices=['bm25', 'dense'],
        default='bm25',
        help='Base retriever: lexical BM25 or NV-Embed-v2 dense retrieval.'
    )
    parser.add_argument(
        '--llm_base_url',
        type=str,
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help='OpenAI-compatible LLM base URL. Defaults to OPENAI_BASE_URL or https://api.openai.com/v1.'
    )
    parser.add_argument('--llm_name', type=str, default='gpt-4o-mini', help='LLM name')
    parser.add_argument('--embedding_name', type=str, default='nvidia/NV-Embed-v2', help='embedding model name')
    parser.add_argument('--max_new_tokens', type=int, default=None, help='Maximum generated tokens per LLM response. ')
    parser.add_argument('--max_retry_attempts', type=int, default=8, help='Maximum retry attempts for LLM API calls.')
    parser.add_argument(
        '--disable_llm_cache',
        type=str,
        default='true',
        help='If set to True, disables SQLite LLM cache reads and writes for this run.'
    )
    parser.add_argument('--save_dir', type=str, default='outputs', help='Save directory')
    parser.add_argument(
        '--index_dir',
        type=str,
        default='outputs/indexes',
        help='Reusable index directory. Default groups by dataset, llm, and embedding under outputs/indexes. Pass an explicit existing dataset index directory to reuse it.'
    )
    parser.add_argument('--max_queries', type=int, default=None, help='Limit evaluation to a deterministic query subset, for example 100 queries.')
    parser.add_argument('--selected_indices_file', type=str, default=None, help='JSON file containing an explicit list of dataset indices to evaluate.')
    parser.add_argument('--sample_seed', type=int, default=42, help='Random-subset seed used to keep methods on the same queries.')
    parser.add_argument('--subset_mode', choices=['first', 'random'], default='random', help='Choose the first N queries or a seeded random subset.')
    parser.add_argument('--trace_state_top_k', type=int, default=5, help='Number of original retrieved docs shown to the state reader.')
    parser.add_argument('--trace_max_next_hop_queries', type=int, default=3, help='Maximum number of TRACE next-hop queries.')
    parser.add_argument('--trace_extra_docs_per_query', type=int, default=3, help='Number of docs retrieved per next-hop query.')
    parser.add_argument('--trace_final_doc_budget', type=int, default=5, help='Final document budget after TRACE replacement.')
    parser.add_argument('--trace_expand_when_insufficient_only', type=str, default='true', help='If true, expand only when conservative state check is insufficient.')
    parser.add_argument('--trace_keep_if_used_doc_ids_empty', type=int, default=2, help='Fallback number of leading original docs to keep if used_doc_ids is empty.')
    parser.add_argument('--trace_parallel_workers', type=int, default=64, help='Parallel workers for TRACE state reading. Retrieval remains serial.')
    parser.add_argument('--trace_max_repair_rounds', type=int, default=4, help='Maximum TRACE repair rounds (positive integer; paper default: 4).')
    parser.add_argument('--trace_stop_when_context_unchanged', type=str, default='true', help='If true, stop dynamic TRACE for a sample when a round leaves its context unchanged.')
    parser.add_argument('--trace_cross_encoder_model', type=str, default='BAAI/bge-reranker-v2-m3', help='Hugging Face cross-encoder model for TRACE next-hop reranking.')
    parser.add_argument('--trace_cross_encoder_candidate_multiplier', type=int, default=5, help='Candidate multiplier before TRACE cross-encoder reranking.')
    parser.add_argument('--trace_initial_cross_encoder_candidate_top_k', type=int, default=20, help='Number of initial retrieval documents to rerank with the TRACE cross-encoder.')
    parser.add_argument('--trace_initial_cross_encoder_final_top_k', type=int, default=5, help='Number of initial retrieval documents to keep after TRACE cross-encoder reranking.')
    parser.add_argument('--trace_cross_encoder_batch_size', type=int, default=32, help='Batch size for TRACE cross-encoder reranking.')
    parser.add_argument('--trace_cross_encoder_device', type=str, default='auto', help='Device for TRACE cross-encoder reranking: auto, cpu, cuda, or a concrete torch device.')
    parser.add_argument('--trace_cross_encoder_max_length', type=int, default=512, help='Maximum sequence length for TRACE cross-encoder reranking.')
    parser.add_argument('--trace_cross_encoder_trust_remote_code', type=str, default='false', help='If true, allow Hugging Face custom model code for TRACE cross-encoder reranking.')
    parser.add_argument('--qa_top_k', type=int, default=5, help='Number of retrieved documents fed to the final QA model.')
    parser.add_argument('--qa_parallel_workers', type=int, default=64, help='Parallel workers for final QA LLM API calls.')
    parser.add_argument('--retrieval_parallel_workers', type=int, default=64, help='Parallel workers for retrieval/reranking over queries.')
    parser.add_argument('--save_intermediate_artifacts', type=str, default='true', help='If true, save per-query retrieval, TRACE state, next-hop retrieval, and QA artifacts.')
    parser.add_argument('--llm_timeout_seconds', type=float, default=180.0, help='HTTP timeout in seconds for each LLM API request.')

    args = parser.parse_args()
    if args.trace_max_repair_rounds < 1:
        parser.error("--trace_max_repair_rounds must be positive")
    start_ts = time.time()

    dataset_name = args.dataset
    save_dir = resolve_run_save_dir(args.save_dir, dataset_name)
    llm_base_url = args.llm_base_url
    llm_name = args.llm_name
    index_dir = resolve_index_dir(args.index_dir, dataset_name, llm_name, args.embedding_name)
    args.resolved_save_dir = save_dir
    args.resolved_index_dir = index_dir

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)
    log_fp, log_path, meta_path, original_stdout, original_stderr = setup_run_logging(args, save_dir)
    final_summary = None

    try:
        print(f"[RUN] save_dir   : {save_dir}")
        print(f"[RUN] index_dir  : {index_dir}")

        corpus_path = Path(__file__).resolve().parents[2] / "reproduce/dataset" / f"{dataset_name}_corpus.json"
        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

        disable_llm_cache = string_to_bool(args.disable_llm_cache)
        trace_expand_when_insufficient_only = string_to_bool(args.trace_expand_when_insufficient_only)
        trace_stop_when_context_unchanged = string_to_bool(args.trace_stop_when_context_unchanged)
        trace_cross_encoder_trust_remote_code = string_to_bool(args.trace_cross_encoder_trust_remote_code)
        save_intermediate_artifacts = string_to_bool(args.save_intermediate_artifacts)

        all_samples_path = Path(__file__).resolve().parents[2] / "reproduce/dataset" / f"{dataset_name}.json"
        with open(all_samples_path, "r", encoding="utf-8") as f:
            all_samples = json.load(f)

        total_num_samples = len(all_samples)
        selected_indices = list(range(total_num_samples))

        if args.selected_indices_file:
            with open(args.selected_indices_file, "r", encoding="utf-8") as f:
                selected_indices = json.load(f)
            if not isinstance(selected_indices, list) or not all(isinstance(i, int) for i in selected_indices):
                raise ValueError("selected_indices_file must contain a JSON list of integer indices")
            if len(set(selected_indices)) != len(selected_indices):
                raise ValueError("selected_indices_file contains duplicate indices")
            if any(i < 0 or i >= total_num_samples for i in selected_indices):
                raise ValueError(f"selected index outside [0, {total_num_samples})")
        elif args.max_queries is not None and args.max_queries > 0 and args.max_queries < total_num_samples:
            if args.subset_mode == 'first':
                selected_indices = list(range(args.max_queries))
            else:
                rng = random.Random(args.sample_seed)
                selected_indices = sorted(rng.sample(range(total_num_samples), args.max_queries))

        samples = [all_samples[i] for i in selected_indices]

        print(
            f"[DEBUG] Evaluation setup: dataset={dataset_name}, "
            f"num_queries={len(samples)}/{total_num_samples}, "
            f"subset_mode={args.subset_mode}, seed={args.sample_seed}"
        )

        subset_record = {
            "dataset": dataset_name,
            "total_num_samples": total_num_samples,
            "num_queries_used": len(samples),
            "subset_mode": args.subset_mode,
            "sample_seed": args.sample_seed,
            "selected_indices_file": args.selected_indices_file,
            "selected_indices": selected_indices
        }
        subset_record_path = os.path.join(save_dir, f"subset_{dataset_name}_{len(samples)}.json")
        if os.path.exists(subset_record_path):
            os.remove(subset_record_path)
        with open(subset_record_path, "w", encoding="utf-8") as f:
            json.dump(subset_record, f, ensure_ascii=False, indent=2)

        print(f"[RUN] subset record: {subset_record_path}")

        all_queries = [s['question'] for s in samples]
        print(f"[DEBUG] actually running {len(all_queries)} queries")

        gold_answers = get_gold_answers(samples)

        try:
            gold_docs = get_gold_docs(samples, dataset_name)
            assert len(all_queries) == len(gold_docs) == len(gold_answers), \
                "Length of queries, gold_docs, and gold_answers should be the same."
            print(
                f"[DEBUG] evaluation enabled: "
                f"#queries={len(all_queries)}, #gold_docs={len(gold_docs)}, #gold_answers={len(gold_answers)}"
            )
        except Exception as e:
            print(f"[ERROR] get_gold_docs or evaluation setup failed: {e}")
            gold_docs = None

        config = BaseConfig(
            save_dir=save_dir,
            index_dir=index_dir,
            llm_base_url=llm_base_url,
            llm_name=llm_name,
            dataset=dataset_name,
            embedding_model_name=args.embedding_name,
            disable_llm_cache=disable_llm_cache,
            max_retry_attempts=args.max_retry_attempts,
            retrieval_top_k=200,
            qa_top_k=args.qa_top_k,
            trace_state_top_k=args.trace_state_top_k,
            trace_max_next_hop_queries=args.trace_max_next_hop_queries,
            trace_extra_docs_per_query=args.trace_extra_docs_per_query,
            trace_final_doc_budget=args.trace_final_doc_budget,
            trace_expand_when_insufficient_only=trace_expand_when_insufficient_only,
            trace_keep_if_used_doc_ids_empty=args.trace_keep_if_used_doc_ids_empty,
            trace_parallel_workers=args.trace_parallel_workers,
            trace_max_repair_rounds=args.trace_max_repair_rounds,
            trace_stop_when_context_unchanged=trace_stop_when_context_unchanged,
            trace_cross_encoder_model=args.trace_cross_encoder_model,
            trace_cross_encoder_candidate_multiplier=args.trace_cross_encoder_candidate_multiplier,
            trace_initial_cross_encoder_candidate_top_k=args.trace_initial_cross_encoder_candidate_top_k,
            trace_initial_cross_encoder_final_top_k=args.trace_initial_cross_encoder_final_top_k,
            trace_cross_encoder_batch_size=args.trace_cross_encoder_batch_size,
            trace_cross_encoder_device=args.trace_cross_encoder_device,
            trace_cross_encoder_max_length=args.trace_cross_encoder_max_length,
            trace_cross_encoder_trust_remote_code=trace_cross_encoder_trust_remote_code,
            qa_parallel_workers=args.qa_parallel_workers,
            retrieval_parallel_workers=args.retrieval_parallel_workers,
            llm_timeout_seconds=args.llm_timeout_seconds,
            embedding_batch_size=8,
            max_new_tokens=args.max_new_tokens,
        )

        if args.retriever == "bm25":
            rag_system = BM25RAGPipeline(global_config=config)
        elif args.retriever == "dense":
            rag_system = DenseRAGPipeline(global_config=config)
        else:
            raise ValueError(f"Unsupported retriever: {args.retriever}")

        print("[RUN] Start indexing...")
        rag_system.index(docs)
        print("[RUN] Indexing finished.")

        print("[RUN] Start retrieval + QA...")
        result = rag_system.rag_qa(
            queries=all_queries,
            gold_docs=gold_docs,
            gold_answers=gold_answers
        )
        print("[RUN] Retrieval + QA finished.")

        if gold_docs is not None:
            if len(result) == 6:
                (
                    queries_solutions,
                    all_response_message,
                    all_metadata,
                    overall_retrieval_result,
                    overall_qa_results,
                    initial_retrieval_result,
                ) = result
            else:
                queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_qa_results = result
                initial_retrieval_result = None

            final_summary = {
                "InitialRecall@2": (
                    initial_retrieval_result.get("Recall@2", None)
                    if initial_retrieval_result is not None
                    else None
                ),
                "InitialRecall@5": (
                    initial_retrieval_result.get("Recall@5", None)
                    if initial_retrieval_result is not None
                    else None
                ),
                "InitialRecall@10": (
                    initial_retrieval_result.get("Recall@10", None)
                    if initial_retrieval_result is not None
                    else None
                ),
                "Recall@2": overall_retrieval_result.get("Recall@2", None),
                "Recall@5": overall_retrieval_result.get("Recall@5", None),
                "Recall@10": overall_retrieval_result.get("Recall@10", None),
                "ExactMatch": overall_qa_results.get("ExactMatch", None),
                "F1": overall_qa_results.get("F1", None),
                "initial_retrieval": initial_retrieval_result,
                "final_retrieval": overall_retrieval_result,
            }

            final_result_path = os.path.join(save_dir, f"final_result_{dataset_name}.json")
            if os.path.exists(final_result_path):
                os.remove(final_result_path)
            with open(final_result_path, "w", encoding="utf-8") as f:
                json.dump(final_summary, f, ensure_ascii=False, indent=2)

            print("\n========== FINAL EVAL ==========")
            print(f"InitialRecall@2 = {final_summary['InitialRecall@2']}")
            print(f"InitialRecall@5 = {final_summary['InitialRecall@5']}")
            print(f"InitialRecall@10= {final_summary['InitialRecall@10']}")
            print(f"Recall@2   = {final_summary['Recall@2']}")
            print(f"Recall@5   = {final_summary['Recall@5']}")
            print(f"Recall@10  = {final_summary['Recall@10']}")
            print(f"ExactMatch = {final_summary['ExactMatch']}")
            print(f"F1         = {final_summary['F1']}")
            print("================================\n")
            print(f"[RUN] final result: {final_result_path}")

            logging.info(f"Final evaluation summary: {final_summary}")
        else:
            queries_solutions, all_response_message, all_metadata = result
            initial_retrieval_result = None
            print("[WARN] gold_docs is None, so retrieval metrics were skipped.")

        if save_intermediate_artifacts:
            save_query_intermediate_artifacts(
                save_dir=save_dir,
                meta_path=meta_path,
                dataset_name=dataset_name,
                selected_indices=selected_indices,
                samples=samples,
                query_solutions=queries_solutions,
                all_response_message=all_response_message,
                all_metadata=all_metadata,
                overall_retrieval_result=overall_retrieval_result if gold_docs is not None else None,
                overall_qa_results=overall_qa_results if gold_docs is not None else None,
                initial_retrieval_result=initial_retrieval_result if gold_docs is not None else None,
            )

        finalize_run_logging(
            log_fp=log_fp,
            log_path=log_path,
            meta_path=meta_path,
            status="success",
            start_ts=start_ts,
            original_stdout=original_stdout,
            original_stderr=original_stderr,
            extra=final_summary,
        )

    except Exception:
        print("\n[RUN][FATAL] Program crashed. Full traceback below:\n")
        traceback.print_exc()
        finalize_run_logging(
            log_fp=log_fp,
            log_path=log_path,
            meta_path=meta_path,
            status="failed",
            start_ts=start_ts,
            original_stdout=original_stdout,
            original_stderr=original_stderr,
            extra=final_summary,
        )
        raise


if __name__ == "__main__":
    main()
