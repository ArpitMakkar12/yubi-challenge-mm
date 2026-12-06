from __future__ import annotations

import heapq

from src.core.types import CancelOrder, NewOrder

Message = NewOrder | CancelOrder


class LatencyQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Message]] = []
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, deliver_tick: int, message: Message) -> None:
        heapq.heappush(self._heap, (deliver_tick, self._sequence, message))
        self._sequence += 1

    def pop_due(self, tick: int) -> Message | None:
        if self._heap and self._heap[0][0] <= tick:
            return heapq.heappop(self._heap)[2]
        return None
