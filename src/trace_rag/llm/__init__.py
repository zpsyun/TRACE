from .base import BaseLLM

def _get_llm_class(config):
    from .openai_gpt import CacheOpenAI
    return CacheOpenAI.from_experiment_config(config)
