from __future__ import annotations

from dataclasses import dataclass
from threading import Condition
from typing import Generic, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class BufferStats:
    accepted: int
    dropped_replaced: int
    rejected_reordered: int


class LatestFrameBuffer(Generic[T]):
    """A one-slot buffer that favors freshness over processing every frame."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._item: tuple[int, T] | None = None
        self._last_sequence = -1
        self._accepted = 0
        self._dropped_replaced = 0
        self._rejected_reordered = 0

    def put(self, sequence: int, item: T) -> bool:
        with self._condition:
            if sequence <= self._last_sequence:
                self._rejected_reordered += 1
                return False
            if self._item is not None:
                self._dropped_replaced += 1
            self._item = (sequence, item)
            self._last_sequence = sequence
            self._accepted += 1
            self._condition.notify()
            return True

    def take(self) -> tuple[int, T] | None:
        with self._condition:
            item = self._item
            self._item = None
            return item

    def wait_take(self, timeout_s: float | None = None) -> tuple[int, T] | None:
        with self._condition:
            if self._item is None:
                self._condition.wait(timeout_s)
            item = self._item
            self._item = None
            return item

    @property
    def stats(self) -> BufferStats:
        with self._condition:
            return BufferStats(
                self._accepted,
                self._dropped_replaced,
                self._rejected_reordered,
            )
