# TRACE

Implementation of **From Context to Working Memory: Organized Evidence Tracking
for Multi-Hop Question Answering**.

**TRACE (Tracking Retrieved Atomic Contextual Evidence)** is a training-free,
modular framework for multi-hop RAG. It maintains a persistent, provenance-grounded
evidence state and repairs a fixed-budget working context across retrieval rounds:

1. Identify atomic evidence requirements and unresolved information needs.
2. Ground candidate facts in supporting quotations or prior verified facts, and
   retain verified facts across rounds.
3. Retrieve and rerank evidence for unresolved needs, prioritizing verified sources
   while replacing redundant or unproductive context.

The final reader answers from the repaired context. This release supports **BM25**
and **NV-Embed-v2**, with **BGE-reranker-v2-m3** and an OpenAI-compatible chat API.

## Installation

Use Python 3.10 and a CUDA-compatible PyTorch build for GPU execution.
Run the following from this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env`. Model weights are downloaded
on first use. For local weights, set `NV_EMBED_MODEL_PATH` and pass
`--trace_cross_encoder_model /path/to/reranker`.

## Quick start

Run a three-question check on MuSiQue:

```bash
python run.py \
  --dataset musique --retriever bm25 \
  --max_queries 3 --subset_mode first \
  --trace_parallel_workers 1 --qa_parallel_workers 1 \
  --retrieval_parallel_workers 1 --save_dir outputs/smoke
```

This makes real API requests. Remove `--max_queries 3` to evaluate all 1,000
questions, and use a distinct `--save_dir` for each run. Supported datasets are
`musique`, `hotpotqa`, and `2wikimultihopqa`. Use `--retriever dense` for NV-Embed-v2;
GPU memory must accommodate both the embedding model and reranker.

Defaults use GPT-4o-mini at temperature 0, a five-document workspace, and up to
four repair rounds. Verified facts persist across rounds, with early stopping
when further repair is unnecessary. See `python run.py --help` for all options.

## Data and outputs

The prepared evaluation subsets contain 1,000 questions each, with 11,656 MuSiQue,
9,811 HotpotQA, and 6,119 2WikiMultiHopQA passages. See
[data provenance](reproduce/dataset/DATA_PROVENANCE.md) for sources and licenses.

The runner appends `_<dataset>` to a custom `--save_dir`; the example above writes
to `outputs/smoke_musique/`. Outputs include EM/F1, retrieval metrics, runtime
metadata, API logs, and per-question artifacts. Use `--index_dir` to reuse dense
indexes.

The method implementation is in `src/trace_rag/core/`; state-reader and QA prompts
are documented in [core prompts](docs/trace_core_prompts.md).

Source-code licensing and upstream attribution review remain pending.
