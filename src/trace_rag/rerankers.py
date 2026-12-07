from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Lazy cross-encoder document reranker for TRACE next-hop retrieval."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, int(batch_size or 1))
        self.max_length = max(1, int(max_length or 512))
        self.trust_remote_code = bool(trust_remote_code)
        self._backend: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None


    def _resolve_device(self) -> str | None:
        if self.device and self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return None

    def _load(self) -> None:
        if self._backend is not None:
            return

        resolved_device = self._resolve_device()
        try:
            from sentence_transformers import CrossEncoder

            kwargs = {"max_length": self.max_length}
            if resolved_device is not None:
                kwargs["device"] = resolved_device
            if self.trust_remote_code:
                kwargs["trust_remote_code"] = True
            self._model = CrossEncoder(self.model_name, **kwargs)
            self._backend = "sentence_transformers"
            logger.info(
                "Loaded TRACE cross-encoder reranker %s with sentence-transformers on %s.",
                self.model_name,
                resolved_device or "default",
            )
            return
        except Exception as exc:
            logger.info(
                "Falling back to transformers cross-encoder for %s: %s",
                self.model_name,
                exc,
            )

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
        except Exception as exc:
            raise
        if resolved_device is not None:
            self._model.to(resolved_device)
        self._model.eval()
        self._backend = "transformers"
        logger.info(
            "Loaded TRACE cross-encoder reranker %s with transformers on %s.",
            self.model_name,
            resolved_device or "default",
        )

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        self._load()
        pairs = [(query, doc) for doc in docs]

        if self._backend == "sentence_transformers":
            scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            return [float(score) for score in scores]

        scores: list[float] = []
        torch = self._torch
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start:start + self.batch_size]
                encoded = self._tokenizer(
                    [pair[0] for pair in batch],
                    [pair[1] for pair in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self._model.device) for key, value in encoded.items()}
                logits = self._model(**encoded).logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    batch_scores = logits[:, -1]
                else:
                    batch_scores = logits.reshape(-1)
                scores.extend(float(score) for score in batch_scores.detach().cpu().tolist())
        return scores

    def rerank(self, *, query: str, docs: list[str], top_k: int) -> tuple[list[str], list[float]]:
        scores = self.score(query, docs)
        ranked = sorted(
            zip(docs, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked = ranked[:max(0, int(top_k or 0))]
        return [doc for doc, _ in ranked], [score for _, score in ranked]
