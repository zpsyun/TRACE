import functools
import hashlib
import json
import os
import sqlite3
import threading
from collections import Counter
from copy import deepcopy
from datetime import datetime
from typing import List, Tuple

import httpx
import openai
from filelock import FileLock
from openai import OpenAI
from packaging import version
from tenacity import retry, stop_after_attempt, wait_fixed

from trace_rag.config import BaseConfig
from ..utils.llm_utils import (
    TextChatMessage
)
from ..utils.logging_utils import get_logger
from .base import BaseLLM, LLMConfig

logger = get_logger(__name__)

def cache_response(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        # get messages from args or kwargs
        if args:
            messages = args[0]
        else:
            messages = kwargs.get("messages")
        if messages is None:
            raise ValueError("Missing required 'messages' parameter for caching.")

        log_context = kwargs.pop("_log_context", None)

        if getattr(self.global_config, "disable_llm_cache", False):
            result = func(self, *args, _log_context=log_context, **kwargs)
            message, metadata = result
            return message, metadata, False

        # get model, seed and temperature from kwargs or self.llm_config.generate_params
        gen_params = getattr(self, "llm_config", {}).generate_params if hasattr(self, "llm_config") else {}
        model = kwargs.get("model", gen_params.get("model"))
        seed = kwargs.get("seed", gen_params.get("seed"))
        temperature = kwargs.get("temperature", gen_params.get("temperature"))

        # build key data, convert to JSON string and hash to generate key_hash
        key_data = {
            "messages": messages,  # messages requires JSON serializable
            "model": model,
            "seed": seed,
            "temperature": temperature,
        }
        key_str = json.dumps(key_data, sort_keys=True, default=str)
        key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()

        # the file name of lock, ensure mutual exclusion when accessing concurrently
        lock_file = self.cache_file_name + ".lock"

        # Try to read from SQLite cache
        with FileLock(lock_file):
            conn = sqlite3.connect(self.cache_file_name)
            c = conn.cursor()
            # if the table does not exist, create it
            c.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    message TEXT,
                    metadata TEXT
                )
            """)
            conn.commit()  # commit to save the table creation
            c.execute("SELECT message, metadata FROM cache WHERE key = ?", (key_hash,))
            row = c.fetchone()
            conn.close()
            if row is not None:
                message, metadata_str = row
                metadata = json.loads(metadata_str)
                self._log_llm_qa(
                    messages=messages,
                    params={
                        "model": model,
                        "seed": seed,
                        "temperature": temperature,
                    },
                    response_message=message,
                    metadata=metadata,
                    cache_hit=True,
                    request_key=key_hash,
                    log_context=log_context,
                )
                # return cached result and mark as hit
                return message, metadata, True

        # if cache miss, call the original function to get the result
        result = func(self, *args, _log_context=log_context, **kwargs)
        message, metadata = result

        # insert new result into cache
        with FileLock(lock_file):
            conn = sqlite3.connect(self.cache_file_name)
            c = conn.cursor()
            # make sure the table exists again (if it doesn't exist, it would be created)
            c.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    message TEXT,
                    metadata TEXT
                )
            """)
            metadata_str = json.dumps(metadata)
            c.execute("INSERT OR REPLACE INTO cache (key, message, metadata) VALUES (?, ?, ?)",
                      (key_hash, message, metadata_str))
            conn.commit()
            conn.close()

        return message, metadata, False

    return wrapper

def dynamic_retry_decorator(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        max_retries = getattr(self, "max_retries", 5)  
        dynamic_retry = retry(stop=stop_after_attempt(max_retries), wait=wait_fixed(1))
        decorated_func = dynamic_retry(func)
        return decorated_func(self, *args, **kwargs)
    return wrapper

class CacheOpenAI(BaseLLM):
    """OpenAI LLM implementation."""
    @classmethod
    def from_experiment_config(cls, global_config: BaseConfig) -> "CacheOpenAI":
        config_dict = global_config.__dict__
        config_dict['max_retries'] = global_config.max_retry_attempts
        cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        return cls(cache_dir=cache_dir, global_config=global_config)

    def __init__(self, cache_dir, global_config, cache_filename: str = None,
                 high_throughput: bool = True,
                 **kwargs) -> None:

        super().__init__()
        self.cache_dir = cache_dir
        self.global_config = global_config

        self.llm_name = global_config.llm_name
        self.llm_base_url = global_config.llm_base_url

        os.makedirs(self.cache_dir, exist_ok=True)
        if cache_filename is None:
            cache_filename = f"{self.llm_name.replace('/', '_')}_cache.sqlite"
        self.cache_file_name = os.path.join(self.cache_dir, cache_filename)

        self._init_llm_config()
        self._init_llmqa_logging()
        llm_timeout_seconds = float(getattr(global_config, "llm_timeout_seconds", 90.0) or 90.0)
        if high_throughput:
            limits = httpx.Limits(max_connections=500, max_keepalive_connections=100)
            client = httpx.Client(
                limits=limits,
                timeout=httpx.Timeout(llm_timeout_seconds, read=llm_timeout_seconds),
            )
        else:
            client = None

        self.max_retries = kwargs.get(
            "max_retries",
            getattr(global_config, "max_retry_attempts", 2),
        )

        self.openai_client = OpenAI(base_url=self.llm_base_url, http_client=client, max_retries=0)

    def _init_llmqa_logging(self) -> None:
        self.llmqa_log_dir = os.path.join(self.global_config.save_dir, "run_logs", "llmqa")
        os.makedirs(self.llmqa_log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.llmqa_log_path = os.path.join(
            self.llmqa_log_dir,
            f"llmqa_{timestamp}_pid{os.getpid()}.jsonl",
        )
        self.llmqa_summary_path = os.path.join(
            self.llmqa_log_dir,
            f"llmqa_summary_{timestamp}_pid{os.getpid()}.json",
        )
        self._llmqa_log_lock = threading.Lock()
        self._llmqa_stats = Counter()
        self._write_llmqa_summary()

    def _write_llmqa_summary(self) -> None:
        summary = {
            "timestamp": datetime.now().isoformat(),
            "pid": os.getpid(),
            "dataset": getattr(self.global_config, "dataset", None),
            "llm_name": self.llm_name,
            "llm_base_url": self.llm_base_url,
            "disable_llm_cache": getattr(self.global_config, "disable_llm_cache", False),
            "log_path": self.llmqa_log_path,
            "total_requests": self._llmqa_stats["total_requests"],
            "cache_hits": self._llmqa_stats["cache_hits"],
            "api_calls": self._llmqa_stats["api_calls"],
            "stage_counts": {
                "qa": self._llmqa_stats["stage_qa"],
                "trace_context_repair_state_reader": self._llmqa_stats[
                    "stage_trace_context_repair_state_reader"
                ],
                "trace_expansion_state_reader": self._llmqa_stats["stage_trace_expansion_state_reader"],
                "unknown": self._llmqa_stats["stage_unknown"],
            },
        }
        with open(self.llmqa_summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def _log_llm_qa(
        self,
        messages: List[TextChatMessage],
        params: dict,
        response_message: str,
        metadata: dict,
        cache_hit: bool,
        request_key: str,
        log_context: dict = None,
    ) -> None:
        log_context = log_context or {}
        stage = log_context.get("stage", "unknown")
        request_source = "cache" if cache_hit else "api"
        record = {
            "timestamp": datetime.now().isoformat(),
            "pid": os.getpid(),
            "llm_name": self.llm_name,
            "llm_base_url": self.llm_base_url,
            "dataset": getattr(self.global_config, "dataset", None),
            "disable_llm_cache": getattr(self.global_config, "disable_llm_cache", False),
            "stage": stage,
            "cache_hit": cache_hit,
            "request_source": request_source,
            "request_key": request_key,
            "params": params,
            "messages": messages,
            "response": response_message,
            "metadata": metadata,
        }

        with self._llmqa_log_lock:
            self._llmqa_stats["total_requests"] += 1
            self._llmqa_stats["cache_hits" if cache_hit else "api_calls"] += 1
            self._llmqa_stats[f"stage_{stage}"] += 1
            with open(self.llmqa_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._write_llmqa_summary()

    def _init_llm_config(self) -> None:
        config_dict = self.global_config.__dict__

        config_dict['llm_name'] = self.global_config.llm_name
        config_dict['llm_base_url'] = self.global_config.llm_base_url
        config_dict['generate_params'] = {
                "model": self.global_config.llm_name,
                "n": config_dict.get("num_gen_choices", 1),
                "temperature": config_dict.get("temperature", 0.0),
            }

        max_new_tokens = config_dict.get("max_new_tokens")
        if max_new_tokens is not None:
            config_dict['generate_params']["max_completion_tokens"] = max_new_tokens

        seed = config_dict.get("seed")
        if seed is not None:
            config_dict['generate_params']["seed"] = seed

        self.llm_config = LLMConfig.from_dict(config_dict=config_dict)
        logger.debug(f"Init {self.__class__.__name__}'s llm_config: {self.llm_config}")

    @cache_response
    @dynamic_retry_decorator
    def infer(
        self,
        messages: List[TextChatMessage],
        _log_context: dict = None,
        **kwargs
    ) -> Tuple[List[TextChatMessage], dict]:
        params = deepcopy(self.llm_config.generate_params)
        if kwargs:
            params.update(kwargs)
        params["messages"] = messages
        params = {key: value for key, value in params.items() if value is not None}
        logger.debug(f"Calling OpenAI GPT API with:\n{params}")

        request_key_data = {
            "messages": messages,
            "model": params.get("model"),
            "seed": params.get("seed"),
            "temperature": params.get("temperature"),
        }
        request_key = hashlib.sha256(
            json.dumps(request_key_data, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        if 'max_completion_tokens' in params and (
            'gpt' not in params['model'] or version.parse(openai.__version__) < version.parse("1.45.0")
        ): # Compatibility with endpoints that use max_tokens.
            params['max_tokens'] = params.pop('max_completion_tokens')

        response = self.openai_client.chat.completions.create(**params)

        response_message = response.choices[0].message.content
        assert isinstance(response_message, str), "response_message should be a string"
        
        metadata = {
            "prompt_tokens": response.usage.prompt_tokens, 
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

        logged_params = deepcopy(params)
        logged_params.pop("messages", None)
        self._log_llm_qa(
            messages=messages,
            params=logged_params,
            response_message=response_message,
            metadata=metadata,
            cache_hit=False,
            request_key=request_key,
            log_context=_log_context,
        )

        return response_message, metadata


