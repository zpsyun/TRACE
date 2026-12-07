# TRACE

TRACE repairs retrieved context for multi-hop question answering while keeping
a fixed final document budget. This repository provides the paper's main
method with BM25 or NV-Embed-v2 retrieval, BGE cross-encoder reranking, and an
OpenAI-compatible chat API.

## Installation

Use Python 3.10 and a CUDA-compatible PyTorch build for GPU execution.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env`. Existing environment
variables take precedence. Model weights are downloaded on first use.
Set `NV_EMBED_MODEL_PATH` for local NV-Embed-v2 weights, and pass a local BGE
path with `--trace_cross_encoder_model`. NV-Embed-v2 loads the model's custom
Hugging Face code. Model weights and credentials are not bundled.

## Run TRACE

The default configuration uses GPT-4o-mini, temperature 0, four repair rounds,
a five-document context budget, and BGE-reranker-v2-m3. Initial retrieval is
reranked from 20 to 5 documents. Each round can issue up to three next-hop
queries, with 15 candidates reranked to 3 documents per query. Verified facts
carry over between rounds. Repair stops early when no further expansion is
needed or the context is unchanged.

Start with a three-question check, choosing an available GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --dataset musique --retriever bm25 \
  --max_queries 3 --subset_mode first \
  --trace_parallel_workers 1 --qa_parallel_workers 1 \
  --retrieval_parallel_workers 1 --save_dir outputs/smoke
```

This downloads BGE weights if necessary and makes real API requests.

For the full evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --dataset musique --retriever bm25 \
  --save_dir outputs/musique_bm25_trace
```

Choose `musique`, `hotpotqa`, or `2wikimultihopqa`. Use `--retriever dense` for
NV-Embed-v2. Dense retrieval requires sufficient GPU memory for the embedding
model and reranker. Both retrieval choices run the same TRACE repair method.

```bash
python run.py --help
```

The CLI exposes retrieval and execution settings plus the main method's
hyperparameters. The default worker count is 64, the API timeout is 180 seconds,
and LLM response caching is disabled. No generation seed or output-token limit
is forced. API/model revisions can change results.

All 1,000 questions are evaluated by default. Select a subset explicitly with
`--max_queries` or `--selected_indices_file`. There are no hardcoded skipped
samples or content edits.

## Outputs

Use a distinct `--save_dir` for each run. The runner appends `_<dataset>` to
that path. Outputs include final EM/F1 and retrieval metrics, runtime metadata,
selected indices, API call logs, and per-question artifacts. For example, the
smoke command writes to `outputs/smoke_musique/`. Dense indexes can be reused
with `--index_dir`. Generated outputs are ignored by Git.

## Project structure

```text
run.py
src/trace_rag/
  runner.py
  config.py
  bm25_rag.py
  dense_rag.py
  core/
  retrievers/
  rerankers.py
  llm/
  embedding/
  embedding_store.py
  prompts/
  evaluation/
  utils/
reproduce/dataset/
docs/trace_core_prompts.md
```

The state-reader and QA prompts are documented in
[core prompts](docs/trace_core_prompts.md).

## Data

The prepared data contains 1,000 questions per dataset and associated corpora:
11,656 MuSiQue documents, 9,811 HotpotQA documents, and 6,119 2Wiki documents.
See [data provenance](reproduce/dataset/DATA_PROVENANCE.md).

```bash
(cd reproduce/dataset && sha256sum --check SHA256SUMS)
```

Source-code licensing and upstream attribution review remain pending.
Dataset license texts are included separately.
