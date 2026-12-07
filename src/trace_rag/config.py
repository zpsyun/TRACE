import os
from dataclasses import dataclass, field
from typing import (
    Literal,
    Union,
    Optional
)

from trace_rag.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BaseConfig:
    """One and only configuration."""
    # LLM specific attributes 
    llm_name: str = field(
        default="gpt-4o-mini",
        metadata={"help": "Class name indicating which LLM model to use."}
    )
    llm_base_url: str = field(
        default=None,
        metadata={"help": "Base URL for the LLM model, if none, means using OPENAI service."}
    )
    max_new_tokens: Union[None, int] = field(
        default=None,
        metadata={"help": "Max new tokens to generate in each inference."}
    )
    num_gen_choices: int = field(
        default=1,
        metadata={"help": "How many chat completion choices to generate for each input message."}
    )
    seed: Union[None, int] = field(
        default=None,
        metadata={"help": "Random seed."}
    )
    temperature: float = field(
        default=0,
        metadata={"help": "Temperature for sampling in each inference."}
    )
    
    ## LLM specific attributes -> Async hyperparameters
    max_retry_attempts: int = field(
        default=8,
        metadata={"help": "Max number of retry attempts for an asynchronous API calling."}
    )
    llm_timeout_seconds: float = field(
        default=180.0,
        metadata={"help": "HTTP timeout in seconds for each LLM API request."}
    )
    qa_parallel_workers: int = field(
        default=64,
        metadata={"help": "Parallel worker count for QA LLM API calls."}
    )
    # Storage specific attributes
    disable_llm_cache: bool = field(
        default=True,
        metadata={"help": "If set to True, disables SQLite LLM cache reads and writes for this run."}
    )

    # Storage specific attributes 
    
    
    
    # Embedding specific attributes
    embedding_model_name: str = field(
        default="nvidia/NV-Embed-v2",
        metadata={"help": "Class name indicating which embedding model to use."}
    )
    embedding_batch_size: int = field(
        default=8,
        metadata={"help": "Batch size of calling embedding model."}
    )
    embedding_return_as_normalized: bool = field(
        default=True,
        metadata={"help": "Whether to normalize encoded embeddings not."}
    )
    embedding_max_seq_len: int = field(
        default=2048,
        metadata={"help": "Max sequence length for the embedding model."}
    )
    embedding_model_dtype: Literal["float16", "float32", "bfloat16", "auto"] = field(
        default="auto",
        metadata={"help": "Data type for local embedding model."}
    )
    
    
    # Retrieval specific attributes
    retrieval_top_k: int = field(
        default=200,
        metadata={"help": "Retrieving k documents at each step"}
    )
    retrieval_parallel_workers: int = field(
        default=64,
        metadata={"help": "Parallel worker count for per-query retrieval and reranking."}
    )
    
    
    # QA specific attributes
    qa_top_k: int = field(
        default=5,
        metadata={"help": "Feeding top k documents to the QA model for reading."}
    )
    trace_state_top_k: int = field(
        default=5,
        metadata={"help": "Number of original retrieved documents shown to the state reader."}
    )
    trace_max_next_hop_queries: int = field(
        default=3,
        metadata={"help": "Maximum number of TRACE next-hop queries to issue."}
    )
    trace_extra_docs_per_query: int = field(
        default=3,
        metadata={"help": "Number of documents retrieved for each TRACE next-hop query."}
    )
    trace_final_doc_budget: int = field(
        default=5,
        metadata={"help": "Maximum number of final documents kept after TRACE replacement."}
    )
    trace_expand_when_insufficient_only: bool = field(
        default=True,
        metadata={"help": "If True, only run next-hop retrieval when the conservative state check is insufficient."}
    )
    trace_keep_if_used_doc_ids_empty: int = field(
        default=2,
        metadata={"help": "Fallback number of leading original documents to keep when expansion is needed but no used_doc_ids are produced."}
    )
    trace_parallel_workers: int = field(
        default=64,
        metadata={"help": "Number of parallel workers for TRACE state reading. Retrieval remains serial."}
    )
    trace_max_repair_rounds: int = field(
        default=4,
        metadata={"help": "Maximum positive number of TRACE repair rounds."}
    )
    trace_stop_when_context_unchanged: bool = field(
        default=True,
        metadata={"help": "If True, dynamic TRACE stops a sample when a repair round leaves the context unchanged."}
    )
    trace_cross_encoder_model: str = field(
        default="BAAI/bge-reranker-v2-m3",
        metadata={"help": "Hugging Face cross-encoder model used for TRACE next-hop reranking."}
    )
    trace_cross_encoder_candidate_multiplier: int = field(
        default=5,
        metadata={"help": "Candidate pool multiplier before cross-encoder reranking TRACE next-hop results."}
    )
    trace_initial_cross_encoder_candidate_top_k: int = field(
        default=20,
        metadata={"help": "Number of initial retrieval documents to rerank with the TRACE cross-encoder."}
    )
    trace_initial_cross_encoder_final_top_k: int = field(
        default=5,
        metadata={"help": "Number of initial retrieval documents to keep after TRACE cross-encoder reranking."}
    )
    trace_cross_encoder_batch_size: int = field(
        default=32,
        metadata={"help": "Batch size for TRACE cross-encoder reranking."}
    )
    trace_cross_encoder_device: str = field(
        default="auto",
        metadata={"help": "Device for TRACE cross-encoder reranking: auto, cpu, cuda, or a concrete torch device."}
    )
    trace_cross_encoder_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length for TRACE cross-encoder reranking."}
    )
    trace_cross_encoder_trust_remote_code: bool = field(
        default=False,
        metadata={"help": "If True, allow Hugging Face custom model code for TRACE cross-encoder reranking."}
    )
    
    # Save dir (highest level directory)
    save_dir: str = field(
        default=None,
        metadata={"help": "Directory to save all related information. If it's given, will overwrite all default save_dir setups. If it's not given, then if we're not running specific datasets, default to `outputs`, otherwise, default to a dataset-customized output dir."}
    )
    index_dir: str = field(
        default=None,
        metadata={"help": "Directory for reusable embedding index artifacts. If not given, defaults to save_dir for backward compatibility."}
    )
    
    
    # Dataset running specific attributes
    ## Dataset running specific attributes -> General
    dataset: Optional[Literal['hotpotqa', 'musique', '2wikimultihopqa']] = field(
        default=None,
        metadata={"help": "Dataset to use. If specified, it means we will run specific datasets. If not specified, it means we're running freely."}
    )
    
    
    def __post_init__(self):
        if self.save_dir is None: # If save_dir not given
            if self.dataset is None: self.save_dir = 'outputs' # running freely
            else: self.save_dir = os.path.join('outputs', self.dataset) # customize your dataset's output dir here
        if self.index_dir is None:
            self.index_dir = self.save_dir
        logger.debug(f"Initializing the highest level of save_dir to be {self.save_dir}")
        logger.debug(f"Initializing the reusable index_dir to be {self.index_dir}")
