from collections import deque
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


class CircularBuffer(Generic[T]):
    def __init__(self, maxlen: int) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be positive")
        self._items: deque[T] = deque(maxlen=maxlen)
        self._lock = Lock()

    def append(self, item: T) -> None:
        with self._lock:
            self._items.append(item)

    def snapshot(self) -> list[T]:
        with self._lock:
            return list(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
