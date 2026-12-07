from .base import BaseEmbeddingModel, EmbeddingConfig

def _get_embedding_model_class(embedding_model_name="nvidia/NV-Embed-v2"):
    if embedding_model_name != "nvidia/NV-Embed-v2":
        raise ValueError("Only nvidia/NV-Embed-v2 is supported; use NV_EMBED_MODEL_PATH for local weights")
    from .NVEmbedV2 import NVEmbedV2EmbeddingModel
    return NVEmbedV2EmbeddingModel
