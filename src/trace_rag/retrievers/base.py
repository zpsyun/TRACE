from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


@dataclass
class RetrievedDocument:
    doc_id: str
    title: str
    text: str
    score: float | None = None
    rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRetriever(Protocol):
    """Common interface for retriever backends used by TRACE."""

    def index(self, corpus: Sequence[str | dict[str, Any]]) -> None:
        ...

    def retrieve(self, queries: Sequence[str], top_k: int) -> list[list[RetrievedDocument]]:
        ...
