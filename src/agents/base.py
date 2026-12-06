from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.core.types import FillReport, QuoteDecision, Snapshot


class BaseAgent(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        raise NotImplementedError
